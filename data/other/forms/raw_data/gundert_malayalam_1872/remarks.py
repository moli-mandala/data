"""Gundert's remarks on the origin of a word in plain English: ``C. Tu. ⟨ഗ⟩ —, fr. ⟨ക⟩`` and the like.

Malayalam letters also stand for the words of the sister languages. They are transcribed like the words
of the dictionary and printed in italics, as are the words that Gundert gives in Latin letters.
"""

from __future__ import annotations

import re
from pathlib import Path

from labels import AUTHORITIES, LANGUAGES, WORKS, alternatives
from malayalam import LETTER, VOWELS
from words import aksharas, begin, complete, joined, middle, translit

NAMES = {name: full for name, full in LANGUAGES.items() if name != "Tdbh"} | {
    "Gond": "Gondi", "Ger": "German", "To": "Toda", "Uriya": "Odia", "Drav": "Dravidian", "Mah": "Marathi", "Tn": "Tamil",
    "Brazil": "Brazilian", "Mal": "Malayalam", "a. S": "Old Sanskrit", "a. T": "Old Tamil", "a. C": "Old Kannada", "a. M": "Old Malayalam"}
OLD = {"S", "Ved"}                                          # their words end in a consonant, not in the half-u
OTHERWISE = {"C", "aC", "a. C", "Te", "Tu"}                # Kannada, Telugu and Tulu, whose words end otherwise than the Malayalam word
SANSKRIT = re.compile("[ഖഘഛഝഠഢഥധഫഭശഷസഹൃ]")             # letters that no Dravidian word has
STOPS = {                                                   # Sanskrit words in -t, -d and -ṭ, which Malayalam writes with ൽ and ൾ
    "ചിൽ": "cit", "സൽ": "sat", "യൽ": "yat", "തൽ": "tat", "പൽ": "pat", "ഉൽ": "ud", "മൽ": "mat", "ദ്യുൽ": "dyut", "ജ്യുൽ": "jyut", "ദുൽ": "dul", "പരാവൽ": "parāvat",
    "ഇരാവൽ": "irāvat", "കസ്മാൽ": "kasmāt", "അകസ്മാൽ": "akasmāt", "അന്യഥാൽ": "anyathāt", "ജഗൽ": "jagat", "മരുൽ": "marut", "ശരൽ": "śarat", "ശശ്വൽ": "śaśvat",
    "സമ്പൽ": "sampat", "ഹരിൽ": "harit", "സമ്രാൾ": "samrāṭ", "ഈൾ": "īḍ", "കദ്-ചിൽ": "kad-cit"}
SPELT = {
    "fr": "from", "der. fr": "from", "Tdbh": "from Sanskrit", "prh": "perhaps", "Prh": "perhaps", "perh": "perhaps", "prob": "probably", "comp": "compare",
    "cfr": "compare", "opp": "opposed to", "orig": "originally", "vu": "colloquially", "esp": "especially", "prop": "properly", "corr": "corrupted from",
    "contr": "contracted", "corrupt": "corrupted", "redupl": "reduplicated", "hon": "honorific", "loc": "locally", "mod": "modern", "obs": "obsolete",
    "imit": "imitative", "med": "medical", "correl": "correlative", "myth": "mythical", "vulg": "vulgar", "po": "in poetry", "bef": "before",
    "VN": "verbal noun", "CV": "causative", "Caus": "causative", "caus": "causative", "denV": "denominative verb", "freqV": "frequentative", "freq": "frequentative",
    "desider": "desiderative", "desid": "desiderative", "intens": "intensive", "p. p": "past participle", "p.p": "past participle", "part. pass": "passive participle",
    "part": "participle", "part. fut": "future participle", "superl": "superlative", "Superl": "superlative", "Compar": "comparative", "compar": "comparative", "Inf": "infinitive", "Imp": "imperative",
    "imp": "imperative", "Imper": "imperative", "Cond": "conditional", "Neg": "negative", "neg": "negative", "f": "feminine", "fem": "feminine", "m": "masculine",
    "masc": "masculine", "n": "neuter", "neut": "neuter", "pl": "plural", "plur": "plural", "adj": "adjective", "adv": "adverb", "pron": "pronoun", "dem": "demonstrative",
    "v. a": "transitive verb", "v. t": "transitive verb", "v. n": "intransitive verb", "pass": "passive", "dimin": "diminutive", "obl": "oblique",
    "Nom": "nominative", "Acc": "accusative", "Dat": "dative", "Gen": "genitive", "Loc": "locative", "Abl": "ablative", "Instr": "instrumental", "instr": "instrumental",
    "Voc": "vocative", "aor": "aorist", "fut": "future", "num": "numeral", "So": "in South Malabar", "No": "in North Malabar", "Palg": "in Palghat", "Trav": "in Travancore",
    "R Cath": "Roman Catholic", "Ker. Mah": "Kēraḷamāhātmyam", "V. C": "causative", "N. pr": "a proper name", "Syr. doc": "in Syrian documents", "mat": "maternal", "Cal": "in Calicut", "Coch": "in Cochin", "Mpl": "among the Mappilas", "So. M": "in South Malabar", "inscr": "in inscriptions",
}
COLOUR = {"colloquially": "colloquial", "locally": "local", "modern": "modern"}      # before the name of a language: vu. T. = colloquial Tamil
APART = {"perhaps", "probably", "properly", "originally", "especially", "compare", "opposed to", "colloquially", "locally"}      # words that open a new remark
EUROPEAN = {"L", "G", "Gr", "Ge", "Ger", "Port", "Fr", "E", "East"}            # these labels stand before a word, never before a meaning
JOINING = {"or", "and", "from", "as", "in", "also", "see", "whence", "hence", "like", "both", "then", "but", "by", "through", "with", "than", "either", "of", "for", "if",
           "not", "rather", "where", "which", "is", "are", "only", "so", "called", "the"}
ABOUT = {"corruption", "corrupt", "corrupted", "negation", "negative", "plural", "pronunciation", "usage", "word", "words", "name", "names", "form", "forms", "adverb",
         "adjectives", "better", "similar", "formed", "abuse", "exists", "used", "usually", "compounded", "derived", "perhaps", "probably", "contracted", "added", "another", "instead", "prefixed", "old",
         "older", "same", "originally", "doc", "hardly", "said", "euphonic", "either", "explained", "opposed", "compare", "though", "even", "generally", "often"}
PARTIAL = {"Gr", "S", "T", "M", "C", "P", "H", "E", "G", "L", "Pat", "Cat", "Pal", "Pay", "Kal", "Hor", "B"}
_works = "|".join(re.escape(name) for name in sorted({*WORKS, *AUTHORITIES, "AK"} - PARTIAL, key=len, reverse=True))
_names = alternatives(NAMES)
_short = "|".join(re.escape(name).replace(r"\ ", " ?") for name in sorted(SPELT, key=len, reverse=True))
TOKEN = re.compile(
    rf"(?P<form>(?P<before>[—–-]\s*)?⟨(?P<words>[^⟩]*)⟩(?P<after>\s*(?:—|-(?!\w)))?)"
    rf"|(?P<five>(?:^|(?<=[;(]\s))5\.(?!\d))"
    rf"|(?P<short>(?<![\w.])(?:(?:Syr\. doc|Ker\. Mah|V\. C)\.|Tdbh\b[.,]*(?:;(?=\s*⟨))?))"
    rf"|(?P<stop>(?<=⟩)\.(?=\s+[A-Z(]))"
    rf"|(?P<drop>(?<![\w.])(?:{_works})\b\.?|(?<![\w.])B\.|(?<![\w.])(?:p\.|page)(?= ?\d)|q\. ?v\.?|\b(?:I{{1,3}}|IV)\b\.?|\bsic\b\.?|(?<![\w.])f\. ?i\.|[\d½¼¾]+(?![\d/])[.,]?)"
    rf"|(?P<language>(?<![\w.])(?:(?:{_names})(?:\.(?![a-z])|(?=[\s,]+(?:{_names})\.)|(?=\s*$)|(?=\s?[⟨—?]))|(?:a?[TCM]|T[eu])(?=[\s;,)])))"
    rf"|(?P<last>\b(?:prec|pree|foll|preceding)\b\.?)"
    rf"|(?P<short_>(?<![\w.])(?:{_short})\.(?!\w))"
    rf"|(?P<root>√)|(?P<sign>[=+&?;,()]|—)|(?P<word>[^\s⟨⟩=+&;,()\[\]√—⟦⟧]+)")
KINDS = ("form", "five", "stop", "drop", "language", "last", "short", "short_", "root", "sign", "word")


class Foreign:
    """The words of other languages in Latin letters that could be taken for English, after foreign.txt."""

    def __init__(self, folder: Path):
        self.words: dict[str, set[str]] = {}
        for line in (folder / "foreign.txt").read_text(encoding="utf-8").splitlines():
            word, *places = line.split()
            self.words[word] = set(places)

    def __call__(self, word: str, place: str) -> bool:
        """Is ``word`` in the paragraph ``place`` (``670:8:0``) a word of another language?"""
        if word in self.words:
            return not self.words[word] or place in self.words[word]
        return not word.isascii() and not word[0].isupper()


def example(text: str, known) -> bool:
    """Is the remark a quotation: ⟨പൂ. തൂക⟩ Bhg., with the word cut short, several words or a work named behind them?"""
    if re.search(rf"(?<![\w.])(?:{_names})\.|(?<![\w.])(?:fr|comp|Tdbh|from|see)\b|[√=+]", text):
        return False
    forms = [closed(form, known) for form in re.findall(r"⟨([^⟩]*)⟩", text)]
    return any(re.search(r"\.\s*\S", form) or len(form.split()) > 2 for form in forms) or bool(re.search(rf"(?<![\w.])(?:{_works})\b", text)) and any(" " in form for form in forms)


def closed(form: str, known) -> str:
    """A form without the blanks that line ends left in it: ⟨മിട റു⟩ is one word, ⟨ചക്ക മാസം⟩ two."""
    parts = re.sub(r"\d+", "", joined(form)).strip(" .:").split()
    i = 0
    while i + 1 < len(parts):
        first, second = parts[i], parts[i + 1]
        short = min(len(aksharas(first)), len(aksharas(second))) < 2
        if second[0] not in VOWELS and "." not in first and (first + second in known or short or len(parts) == 2 and first not in known and second not in known):
            parts[i:i + 2] = [first + second]
        else:
            i += 1
    return " ".join(parts)


def shown(form: str, before: bool, after: bool, word: str, known, final: str, language: str = "") -> str:
    """The transcription of a form; ``⟨ഗ⟩ —`` beside കറുപ്പു is the beginning of a word, — ⟨രി⟩ the end of one, — ⟨രി⟩ — a syllable inside it.

    A beginning is written out for Tamil and Sanskrit. Kannada, Telugu and Tulu words end otherwise than the Malayalam word
    (sūḍu, not *sūṭuka*), so it stays as it is printed: *sū-*.
    """
    form = closed(form, known)
    if not final and form in STOPS:
        return STOPS[form]
    if form.endswith("വ്"):                                 # ചെവ്, the root of ചുവ
        final = ""
    if after and language in OTHERWISE:
        return translit(form, "") + "-"
    if after and word and len(aksharas(form)) < 3 and " " not in form + word:
        form = before and middle(word, form) or begin(word, form)      # — രി —: a syllable inside the word
    elif before and word and " " not in form + word:
        form = complete(word, form, known) or form
    return translit(form, final)


def _parts(text: str, word: str, place: str, foreign: Foreign, known, near: dict[str, str], old: bool) -> list[tuple[str, str]]:
    """The remark cut into forms, languages, English words and signs."""
    parts: list[tuple[str, str]] = []
    language = "S" if old else ""
    for match in TOKEN.finditer(text):
        what, value = next((name.rstrip("_"), match.group(name)) for name in KINDS if match.group(name))
        value = value.strip()
        last = parts[-1] if parts else ("", "")
        if what == "form":
            names = [name for name in re.split(r"\s*[,&]\s*|\s+or\s+|\s*(?=[+=])", match.group("words")) if re.search(f"[{LETTER}]", name)]
            for i, name in enumerate(names):
                if name[0] in "+=" or parts and parts[-1][0] == "form":
                    parts.append(("sign", name[0] if name[0] in "+=" else ","))
                    name = name.lstrip("+= ")
                before, after = bool(match.group("before")) and not i, bool(match.group("after")) and i == len(names) - 1
                parts.append(("form", f"<i>{shown(name, before, after, word, known, '' if language in OLD or not language and SANSKRIT.search(name) else 'u', language)}</i>"))
        elif what == "language":
            language = re.sub(r"(?<=\.)(?=\w)", " ", re.sub(r"\W+$", "", value))
            if last[0] == "text" and last[1] in COLOUR:
                parts[-1] = ("text", COLOUR[last[1]])
            parts.append(("language", NAMES[language]))
        elif what == "five":
            parts.append(("language", "all five Dravidian languages"))
        elif what == "stop":
            parts.append(("sign", ";"))
        elif what == "last":
            parts.append(("form", f"<i>{near['foll' if value.startswith('foll') else 'prec']}</i>"))
        elif what == "short":
            short = SPELT[re.sub(r"(?<=\.)(?=\w)", " ", value.rstrip(".,;"))]
            if short == "from Sanskrit" and old:                                    # beside a Sanskrit word: what became of it
                short = "tadbhava"
            language = "S" if short == "from Sanskrit" else language
            parts.append(("text", short))
        elif what == "root":
            parts.append(("root", "root"))
        elif what == "sign":
            if value != "—" and not (value == "=" and last[0] == "language" or value == "," and last[0] == "root"):
                parts.append(("sign", value))
        elif what == "word":
            plain = value.strip(".:;'\"’“”?!")
            if plain == "id":
                parts.append(("word", "the same"))
            elif not plain:
                continue
            elif foreign(plain, place) or last[0] == "language" and language in EUROPEAN:
                if last[0] == "latin":
                    parts[-1] = ("latin", f"{last[1][:-4]} {plain}</i>")
                else:
                    parts.append(("latin", f"<i>{plain}</i>"))
            else:
                parts.append(("word", value.strip(".:;\"“”?!")))
            if plain and value.endswith("?"):
                parts.append(("sign", "?"))
    return parts


def _phrase(run: list[tuple[str, str]]) -> str:
    return re.sub(r" ,", ",", " ".join(value for _, value in run))


def _glosses(parts: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Put the English words that give the meaning of the form or language before them in one part ``gloss``."""
    out: list[tuple[str, str]] = []
    parts = [("word", "and") if part == ("sign", "&") and 0 < i < len(parts) - 1 and parts[i - 1][0] == parts[i + 1][0] == "word" else part for i, part in enumerate(parts)]
    i = 0
    while i < len(parts):
        if parts[i][0] != "word":
            out.append(parts[i])
            i += 1
            continue
        end = i
        while end + 1 < len(parts) and (parts[end + 1][0] == "word" or parts[end + 1] == ("sign", ",") and end + 2 < len(parts) and parts[end + 2][0] == "word"):
            end += 1
        run, following = [(kind, value.lower() if value.lower() in JOINING else value) for kind, value in parts[i:end + 1]], parts[end + 1] if end + 1 < len(parts) else ("", "")
        i = end + 1
        if run[0][1] == "also" and len(run) > 1 and out and out[-1][0] == "language" and run[1][1].lower() not in JOINING | ABOUT:
            out.append(run.pop(0))
            parts_before = ("language", "")
        else:
            parts_before = out[-1] if out else ("", "")
        tail: list[tuple[str, str]] = []
        first, about = run[0][1].lower() if run else "", run[-1][1] == "of" and following[0] in ("form", "latin")
        if following[0] in ("form", "latin", "language", "root", "text") or following == ("sign", "="):
            while run and (run[-1][1].lower() in JOINING or run[-1] == ("sign", ",")):
                tail.insert(0, run.pop())
        last = parts_before
        behind = last[0] in ("form", "latin", "language", "root") or last == ("sign", "=") or last[0] == "text" and last[1] in SPELT.values() and "verb" in last[1]
        comma = last == ("sign", ",") and len(out) > 1 and out[-2][0] in ("form", "latin")
        behind = behind or not out                                             # the remark opens with what the word meant at first: ``(digger, √ ⟨ഖൻ⟩)``
        behind = behind or last[0] == "sign" and len(out) > 1 and out[-2][0] in ("form", "latin") and (last[1] == "?" or last[1] == ";" and first == "to")
        if run and not about and (behind or comma) and first not in ABOUT and (first not in JOINING or first == "the" and len(run) > 1):
            if comma:
                out.pop()
            out.append(("gloss", _phrase(run)))
        elif run and not about and last == ("sign", ";") and len(out) > 1 and out[-2][0] == "gloss" and first not in ABOUT | JOINING:
            out.pop()
            out[-1] = ("gloss", f"{out[-1][1]}; {_phrase(run)}")
        else:
            out += run
        out += tail
    return out


def spell_out(text: str, word: str, place: str, foreign: Foreign, known, near: dict[str, str], old: bool = False) -> str:
    """One remark on ``word``, written out.

    ``near`` holds the words that ``prec.`` and ``foll.`` stand for; ``old`` says that the word is Sanskrit,
    so that the roots beside it end in a consonant.
    """
    if example(text, known):
        return ""
    parts = _glosses(_parts(text, word, place, foreign, known, near, old))
    out = ""
    for i, (kind, value) in enumerate(parts):
        last, following = parts[i - 1] if i else ("", ""), parts[i + 1][0] if i + 1 < len(parts) else ""
        if kind == "sign" and value in ",;)?":
            out = out.rstrip(" ,;" if value in ",;" else " ") + value + " "
            continue
        if kind == "sign" and value == "(":
            out += value
            continue
        if kind == "gloss":
            value = "‘" + value.strip(" .;,:") + "’"
        elif kind == "sign":
            value = "and" if value == "&" else value
        elif kind == "language":
            first = end = i                                 # a language that stands behind its word: ``⟨X⟩ T. C. to seek``
            while first and parts[first - 1][0] == "language":
                first -= 1
            while end + 1 < len(parts) and parts[end + 1][0] == "language":
                end += 1
            behind = (first and parts[first - 1][0] in ("form", "latin") and (end + 1 == len(parts) or parts[end + 1][0] in ("gloss", "sign"))
                      and not (first > 1 and parts[first - 2][0] == "language"))
            if behind:
                value = ("(" if i == first else "") + value + (")" if i == end else "")
            if last[0] == "language" or last[0] in ("form", "latin", "gloss") and not behind:
                out = out.rstrip(" ,") + ", "
        elif kind in ("latin", "form", "root") and last[0] in ("latin", "form", "gloss") or kind == "root" and last[0] == "word" and last[1] not in ABOUT | JOINING or kind == "text" and (value in APART and last[0] in ("latin", "form", "gloss") or last[0] == "language"):
            out = out.rstrip(" ,") + ", "
        out += value + " "
    out = re.sub(r"\s+([,;)?])", r"\1", " ".join(out.split()))
    out = re.sub(r"(?:[,;]\s*)+([;,])", r"\1", out)
    out = re.sub(r"\b(from Sanskrit|perhaps from Sanskrit),? (?:of|from)\b", r"\1", out).replace("from Sanskrit,", "from Sanskrit").replace("from from", "from")
    out = re.sub(r"\(\s*\)", "", out).strip(" ,;.+")
    return out if re.search(r"[^\W\d_]", out) else ""
