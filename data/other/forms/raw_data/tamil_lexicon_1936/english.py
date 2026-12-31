"""Word the English meanings: abbreviations written out, authorities and references taken off."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tamil

# Subject labels, printed in brackets before a meaning.
SUBJECTS = {
    "Mus": "music", "Gram": "grammar", "Šaiva": "Šaiva philosophy", "Saiva": "Šaiva philosophy", "Šāiva": "Šaiva philosophy",
    "Astrol": "astrology", "Aštrol": "astrology", "Rhet": "rhetoric", "Jaina": "Jaina philosophy", "Jaịna": "Jaina philosophy",
    "Jaina Myth": "Jaina mythology", "Myth": "mythology", "Pros": "prosody", "Puṟap": "poetics of war and public life",
    "Purap": "poetics of war and public life", "Puṟam": "poetics of war and public life", "Akap": "poetics of love", "Akam": "poetics of love",
    "Log": "logic", "Astron": "astronomy", "Aston": "astronomy", "Nāṭya": "dance", "Nātya": "dance", "Nāṭyā": "dance", "Natya": "dance",
    "Naṭya": "dance", "Buddh": "Buddhist philosophy", "Budh": "Buddhist philosophy", "Buddh. & Jaina": "Buddhist and Jaina philosophy",
    "Buddha and Jaina": "Buddhist and Jaina philosophy", "Yōga": "yoga", "Yoga": "yoga", "Phil": "philosophy", "Poet": "poetics",
    "Arith": "arithmetic", "Math": "mathematics", "Erot": "erotics", "Legal": "law", "Leg": "law", "Law": "law", "Advaita": "Advaita philosophy",
    "Advaita phil": "Advaita philosophy", "Arch": "architecture", "Weav": "weaving", "Dram": "drama", "Drama": "drama",
    "Palmistry": "palmistry", "Naut": "nautical", "Vaiṣṇ": "Vaiṣṇava", "Vaiṣṇa": "Vaiṣṇava", "Vaiṣṇava": "Vaiṣṇava", "Med": "medicine",
    "Anat": "anatomy", "Sāṅkhya": "Sāṅkhya philosophy", "Tantra": "Tantra", "Vēdānta": "Vēdānta philosophy", "Vedānta": "Vēdānta philosophy",
    "Nyāya": "Nyāya philosophy", "Mīmāṃsā": "Mīmāṃsā philosophy", "Engin": "engineering", "Chess": "chess", "Alch": "alchemy",
    "Vēdic": "Vedic", "Mil": "military", "Geography": "geography", "Atheistic": "atheist philosophy", "Bot": "botany", "Insc": "inscriptions",
    "Fig": "figurative", "Slang": "slang", "Hist": "history", "Impers": "impersonal", "Hon. pl": "honorific plural", "Arabicized": "Arabicized",
}

_FIGURE = "\\d₀-₉½¼¾⅛⅜⅝⅞⅓⅔⅙⅚⅕⅖⅒"
_SIZE = {"l": "large", "m": "medium-sized", "s": "small"}
_GROWTH = {"tr": "tree", "sh": "shrub", "cl": "climber", "cr": "creeper"}

# "country fig." is a tree
_NO_TREE = "".join(f"(?<!{x}[ -])" for x in ("leaved", "ountry", "luster", "tone", "hite", "ild", "Java", "evil", "ivated", "reeper", "ooded"))

_COUNT = "|".join(f"(?<={x} )" for x in ("two", "three", "four", "five", "six", "seven", "eight", "ten", "twelve", "sq.", "square", "cubic"))

# Abbreviation -> words. Longer ones first; each is matched as a whole word with its full stop.
_ABBREVIATIONS = [
    (r"as dist\. ?fr\.,?", "as distinguished from"), (r"dist\. ?fr\.,?", "as distinguished from"), (r"(?<=Tanjore )dist\.", "district"),
    (r"dist\.", "distinguished"),
    (r"[Oo]nom\. imit\.", "onomatopoeic imitation"), (r"[Oo]nom\. expr\.", "onomatopoeic expression"), (r"[Oo]nom\. words?", "onomatopoeic word"),
    (r"[Oo]nom\.", "onomatopoeic"), (r"V\. term\.", "verb termination"), (r"term\.", "termination"), (r"Tense part\.", "tense particle"),
    (r"[Pp]art\.", "particle"), (r"gen\.", "genitive"), (r"opt\.", "optative"), (r"fut\.", "future"), (r"rel\.", "relative"),
    (r"[Ii]mpers\.", "impersonal"), (r"[Aa]ppel\.", "appellative"), (r"[Ee]xpl\.", "expletive"), (r"Conj\. forms", "conjugated forms"),
    (r"verbal n\.", "verbal noun"), (r"vbl\. n\.", "verbal noun"), (r"[Ii]nterrog\.", "interrogative"), (r"[Dd]emonstr\.;?", "demonstrative"),
    (r"c\. in\.", "cubic inches"), (r"c\. ft\.", "cubic feet"), (r"cub?\.", "cubic"), (rf"(?<=[{_FIGURE}] )grs?\.", "grains"), (r"(?<=th )cc\.", "centuries"),
    (r"NE\.", "north-east"), (r"NW\.", "north-west"), (r"SE\.", "south-east"), (r"SW\.", "south-west"), (r"(?<=\d )a\. ?m\.", "a.m."),
    (r"prob\.", "probably"), (r"Prob\.", "probably"), (r"perh\.", "perhaps"), (r"mod\.", "modern"), (r"anc\.", "ancient"), (r"[Oo]pp\. ?to", "opposed to"), (r"opp\.", "opposed"), (r"fr\.", "from"),
    (r"expr\. of", "expression of"), (r"Expr\. of", "expression of"), (r"expr\.", "expression"), (r"Expr\.", "expression"),
    (r"esp\.", "especially"), (r"Esp\.", "especially"), (r"usu\.", "usually"), (r"Usu\.", "usually"), (r"gen(?:er|l)?lly\.", "generally"),
    (r"accg\. to", "according to"), (r"accg\.", "according to"), (r"pers\. pl\.", "person plural"), (r"pers\. sing\.", "person singular"),
    (r"pers\. pron\.", "personal pronoun"), (r"pers\.", "person"), (r"sing\.", "singular"), (r"pl\. of", "plural of"), (r"pl\.", "plural"),
    (r"suff\.", "suffix"), (r"Suff\.", "suffix"), (r"pref\.", "prefix"), (r"Pref\.", "prefix"), (r"vbl\.", "verbal"), (r"Vbl\.", "verbal"),
    (r"pple\.", "participle"), (r"imp\.", "imperative"), (r"Imp\.", "imperative"), (r"loc\.", "locative"), (r"dat\.", "dative"),
    (r"abl\.", "ablative"), (r"accus?\.", "accusative"), (r"instr\.", "instrumental"), (r"nom\.", "nominative"), (r"voc\.", "vocative"),
    (r"Voc\.", "vocative"), (r"neg\.", "negative"), (r"Neg\.", "negative"), (r"caus\.", "causative"), (r"Caus\.", "causative"),
    (r"interrog\.", "interrogative"), (r"demonstr?\.", "demonstrative"), (r"[Dd]emonst\.", "demonstrative"), (r"conj\.", "conjunction"),
    (r"adj\.", "adjective"), (r"adv\.", "adverb"), (r"Adv\.", "adverb"), (r"pron\.", "pronoun"), (r"prep\.", "preposition"),
    (r"masc\.", "masculine"), (r"fem\.", "feminine"), (r"Fem\.", "feminine"), (r"neut\.", "neuter"), (r"hon\.", "honorific"),
    (r"lit\.,?", "literally"), (r"Lit\.,?", "literally"), (rf"{_NO_TREE}fig\.", "figuratively"), (r"Fig\.(?=,? [a-z])", "figuratively"),
    (r"Vulg?\. for", "vulgar for"), (r"Abbrev\. of", "abbreviation of"), (r"abbrev\. of", "abbreviation of"), (r"Abbr\. of", "abbreviation of"),
    (r"Paraphr\. of", "paraphrase of"), (r"Var\. of", "variant of"), (r"Corr\. of", "corruption of"), (r"corr\. of", "corruption of"),
    (r"viz\.,?", "namely"), (r"i\. ?e\.,?", "that is"), (r"for e\. ?g\.,?", "for example"), (r"e\. ?g\.,?", "for example"), (r"cf\.", "compare"), (r"sc\.", "namely"),
    (r"Vaiṣṇ\.", "Vaiṣṇava"), (r"Buddh\.", "Buddhist"), (r"Poet\.", "poetic"), (r"Nels\.", "Nelson"), (r"Skt\.", "Sanskrit"), (r"Tam\.", "Tamil"), (r"Tel\.", "Telugu"), (r"Mt\.", "Mount"), (r"St\.", "Saint"), (r"(?<=Indian )myth\.", "mythology"), (r"myth\.", "mythological"),
    (r"astrol\.", "astrological"), (r"astron\.", "astronomical"), (r"(?<!black )(?<!green )(?<!horse )(?<!red )(?<!Bengal )(?<!of )gram\.(?= [a-z])", "grammatical"), (r"mus\.", "musical"),
    (r"Tinn\.", "Tinnevelly"), (r"Madr\.", "Madras"), (r"(?<=\d )lbs\.", "pounds"), (r"(?<=\d )lb\.", "pound"), (r"(?<=\d )ozs?\.", "ounces"), (r"ozs?\.", "ounce"),
    (rf"(?<=[{_FIGURE}] )in\.", "inches"), (rf"(?:{_COUNT})in\.", "inches"), (rf"(?<=[{_FIGURE}] )ft\.", "feet"), (rf"(?:{_COUNT})ft\.", "feet"),
    (rf"(?<=[{_FIGURE}] )yds\.", "yards"), (r"sq\.", "square"),
    (r"(?<=\d )min\.", "minutes"), (r"(?<=\d )h\.", "hours"), (r"(?<=\d )hrs?\.", "hours"), (r"(?<=\d )m\.", "minutes"),
    (r"(?<=(?:st|nd|rd|th) )(?:cent\.|[cC]\.)", "century"), (r"(?<=(?:st|nd|rd|th))(?:cent\.|[cC]\.)", " century"),
    (r"Br\.", "British"), (r"Govt\.", "Government"), (r"Dt\.", "District"), (r"dt\.", "district"), (r"Dist\.", "District"),
    (r"S\. India\b", "South India"), (r"N\. India\b", "North India"), (r"S\. W\.|S\.W\.|S W\.", "south-west"), (r"N\. W\.|N\.W\.|N W\.", "north-west"),
    (r"S\. E\.|S\.E\.|S E\.", "south-east"), (r"N\. E\.|N\.E\.|N E\.", "north-east"),
    (r"S\. Arcot", "South Arcot"), (r"N\. Arcot", "North Arcot"), (r"(?<=[Tt]he )E\.", "east"), (r"(?<=[Tt]he )W\.", "west"),
    (r"(?<=[Tt]he )N\.", "north"), (r"(?<=[Tt]he )S\.", "south"), (r"[Aa]pplied in", "applied in"),
    (r"[Tt]ransf\.,?", "by transference"), (r"[Pp]hil\.", "philosophy"), (r"pples\.", "participles"), (r"abst\.", "abstract"),
    (r"affirm\.", "affirmative"), (r"poet\.", "poetic"), (r"[Ii]mit\.", "imitative"), (r"cir\.", "about"), (r"interj\.", "interjectional"),
    (r"(?<=an )int\.", "interjection"), (r"aux\.", "auxiliary"), (r"MSS\.", "manuscripts"), (r"MS\.", "manuscript"), (r"op\. to", "opposed to"),
    (r"Ft\.", "Fort"), (r"Pt\.", "Point"), (r"Trav\.", "Travancore"), (r"S\. (?=Kanara|Travancore|Malabar)", "South "), (r"skt\.", "Sanskrit"),
    (r"(?<=\bone )ft\.", "foot"), (r"(?<=\d )as\.", "annas"), (r"(?<=\d )ps\.", "pies"), (r"J\.", "Jaffna"),
    (r"Mon\.", "Monday"), (r"Tues?\.", "Tuesday"), (r"Wed\.", "Wednesday"), (r"Thurs?\.", "Thursday"), (r"Fri\.", "Friday"), (r"Sat\.", "Saturday"),
    (r"Sun\.", "Sunday"), (r"Jan\.", "January"), (r"Feb\.", "February"), (r"Aug\.", "August"), (r"Sept?\.", "September"), (r"Oct\.", "October"),
    (r"Nov\.", "November"), (r"Dec\.", "December"), (r"intr\.", "intransitive"), (r"tr\.", "transitive"),
]
_WORDS = [(re.compile(rf"(?<![\w.])(?:{pattern})(?![\w])"), words) for pattern, words in _ABBREVIATIONS]
_SENTENCE = [  # words that a sentence begins with, and may be abbreviated there too
    (re.compile(rf"^(?P<before>\W*){found}\.(?=\s)"), words)
    for found, words in (("Term", "Termination"), ("Hon", "Honorific"), ("Sing", "Singular"), ("Neut", "Neuter"), ("Pers", "Personal"), ("Nom", "Nominative"), ("Adj", "Adjective"))
]

_AUTHORITY = re.compile(r"\s*\((?:[^()]|\([^()]*\))*\^[^^]*\^(?:[^()]|\([^()]*\))*\)\s*\.?")
_LAST = re.compile(  # an abbreviation at the end, which is not "to sing." or "country fig."
    r"(?:\b(?:pl|(?<!to )sing|pple|adj|adv|suff|pref|loc|c|opt|impers|abl|dat|voc|dist|myth|Skt|used fig)|(?<=th )cent|"
    rf"(?<=[{_FIGURE}] )(?:in|ft|yds|lbs?|ozs?|grs?))\.[\s;,]*$"
)
_COLLECTION = re.compile(r"\s*\((?:Nels|R\. F|[Ii]nsc|[Pp]udu)\.[^()‹›]*\)\s*\.?(?!\s*[A-Z])")  # "(Nels.)", "(Insc. Pudu. 287.)"
_SOURCE = re.compile(r"\s*\((?=[^()]*[\d.])[\s\d.,;:&-]*(?:‹[^›]*›[\s\d.,;:&ivxlc-]*)+\)\s*\.?|\s*\(‹(?:மலை|பிங்|திவா|சூடா|சங். அக|யாழ். அக)›\)")
_NUMBERS = r"\d+(?:\s*[-–]\s*\d+)?(?:\s*(?:,|&|and)\s*\d+(?:\s*[-–]\s*\d+)?)*"
_REFERENCE = re.compile(
    rf"(?P<how>\b[Ss]ee'?|\b[Aa]lso|\bcf\.|\bCf\.|=)\s*,?\s*‹(?P<word>[^›]*)›(?P<after>(?:\s*,?\s*{_NUMBERS})?)\s*[.;]*"
)
_PLANT = re.compile(r",?\s*(?<![\w.])(?:([1lms])\.\s?)?(tr|sh|cl|cr)\.(?=[\s,;]|$)")
_METRE = re.compile(r"\s*\((?:[\s⟨?⟩ƨ|̮–—-]|‹|›)+\)")  # signs for long and short syllables


NEW = "\1"  # before what follows a reference inside a meaning, where a capital letter only opens a sentence


@dataclass
class Reference:
    how: str  # see, also, cf
    word: str  # Tamil, with homonym number
    sense: str = ""


@dataclass
class English:
    text: str = ""
    subjects: list[str] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    authorities: list[str] = field(default_factory=list)
    lead: str = ""  # "Sanskrit" names etc. that stood before the meaning


def _mention(found: re.Match) -> str:
    """A Tamil word named inside the sentence, romanised; what follows a semicolon is its Tamil explanation."""
    text = re.sub(r"\s*\([^()]{1,25}\.\)", "", found[1])  # a source: "(திவா.)"
    word = re.split(r";|\.\s", text)[0].strip(" .,")
    word = re.sub(r"\s(?=[டணறனளழ])", "", word)  # these cannot begin a word: DSAL kept the blank of a line end
    return tamil.roman(re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", "", word)) if word else ""


def reference(word: str) -> str:
    """The word of "See ‹படமாடம். (மலை.)›" without the source that DSAL tagged with it."""
    return re.split(r"\.\s|;|\s*\(", word.strip())[0].strip(" .,")


def word(text: str) -> English:
    out = English()

    def authority(found: re.Match) -> str:
        out.authorities.append(re.sub(r"[()^\s]", "", found[0]).strip("."))
        return ""

    text = _SOURCE.sub("", _COLLECTION.sub(authority, _AUTHORITY.sub(authority, _METRE.sub("", text))))
    while found := re.match(r"\s*\(([^()‹›_]{2,40}?)\.?\)\s*", text):
        subject = SUBJECTS.get(found[1].strip(" ."))
        if not subject:
            break
        out.subjects.append(subject)
        text = text[found.end():]

    def refer(found: re.Match) -> str:
        if found["how"] in ("cf.", "Cf.", "=", "also") and not re.match(r"\s*$|\s*[.;]", text[found.end() - 1:]):
            return found[0]
        out.references.append(Reference(found["how"].strip("'.").lower(), reference(found["word"]), found["after"].strip(" ,")))
        return f"; {NEW}"

    text = _REFERENCE.sub(refer, text)
    text = _PLANT.sub(lambda m: f", {_SIZE['l' if m[1] == '1' else m[1]] + ' ' if m[1] else ''}{_GROWTH[m[2]]}", text)
    text = re.sub(r"\s*,?\s*\(?_?\bq\. ?v\._?\)?\.?|,\s*q\. ?v(?=\s*(?:;|$))", "", text)
    text = re.sub(r"‹([^›]*)›", _mention, text)
    text = re.sub(r"\^?A\^?\. ?\^?D\^?\.?\^?", "AD", re.sub(r"\^?B\^?\. ?\^?C\^?\.?\^?", "BC", text))
    text = re.sub(r"[_^]", "", text)
    text = re.sub(r"(?<=\d)(?=(?:ft|in)\.)", " ", re.sub(r"(?<=\d)(st|nd|rd|th)\. ?(?=c\.)", r"\1 ", text))
    if "." in text.rstrip(" .;,") or _LAST.search(text):
        for pattern, words in _SENTENCE:
            text = pattern.sub(rf"\g<before>{words}", text)
        for pattern, words in _WORDS:
            text = pattern.sub(words, text)
        text = _COMMA.sub(",", text)
    out.text = tidy(text)
    return out


# "To walk about. promenade": a full stop before a small letter is a comma, but for these abbreviations
_COMMA = re.compile(r"(?<!\betc)(?<!\bvar)(?<!\b[a-z])(?<!\.)(?<=[\w)])\.(?=\s+[a-zāīūēōṭḍṇšṣ]{2})")


def tidy(text: str) -> str:
    text = re.sub(rf"{NEW}(?!\s*[A-ZŠ])", "", text.replace("''", "'"))
    text = re.sub(r"\s*\.\s?\.\s?\.\s*", " … ", text)
    text = re.sub(r"-\s+(?=[a-zāīūṛēōṭḍṇšṣṃḥṅñḷ]{2,})(?!and\b|or\b)", "-", text)  # DSAL keeps the hyphen of a line end
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;:.)])", r"\1", text)
    text = re.sub(r"(\(?)\s*=\s*", lambda m: "(= " if m[1] else " = ", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"(?<!\betc)\.(?=\))", "", text)
    text = re.sub(rf"(?<=;) ?{NEW} ?", f" {NEW}", text)
    text = re.sub(r"(?:[,.](?=\s*;)|(?<=;)\s*[,;:.])+", "", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)
    text = re.sub(r"(?:^|[\s,;:.]+)\?$", "", text.strip(f" ,;:.—–{NEW}"))  # the end of a question in Tamil
    while text.count(")") > text.count("(") and text.endswith(")"):
        text = text[:-1].rstrip(" ,;:.")
    return re.sub(r"\betc\b(?!\.)", "etc.", re.sub(r" {2,}", " ", text).strip())
