"""Read what stands before the meaning: the headword and its other spellings, word classes and the etymology.

    Tanaya & tanuya^1^ (adj.) (-˚) [origin] …     Apakāra & ˚ka …     Anu(g)gaṇhāti …     *Asati (& {Asanāti} q. v.) …
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from markup import LETTER, REF, closing_any, line

LABELS = {                                               # a printed label → tags
    "adj": "adj", "adv": "adv", "nt": "noun n", "f": "noun f", "m": "noun m", "n": "noun", "fem": "noun f", "ntr": "noun n",
    "indecl": "indecl", "interj": "interj", "num": "num", "card": "num", "ord": "num ord", "pron": "pron", "prep": "prep",
    "pref": "prefix", "prefix": "prefix", "suffix": "suffix", "suff": "suffix", "pp": "pp", "ppr": "participle pres", "grd": "participle fut pass",
    "ger": "ger", "inf": "inf", "caus": "caus", "pass": "pass", "denom": "denom", "desid": "desiderative", "intens": "intensive",
    "part": "part", "pl": "pl", "sg": "sg", "neg": "", "interr": "interr", "rel": "relative", "demonstr": "demonstrative",
    "onom": "onomatopoeia", "onomat": "onomatopoeia", "poet": "poetic", "conj": "conj", "pers": "personal", "ind": "indecl",
    "adj.-suffix": "suffix adj", "adj.-pref": "prefix", "v": "verb", "particle": "part", "exclam": "interj", "numeral": "num",
    "ad": "adj", "avj": "adj", "udj": "adj", "nṭ": "noun n", "dt": "noun n", "nf": "noun n", "acc": "acc", "loc": "loc", "instr": "instr",
    "abl": "abl", "gen": "gen", "dat": "dat", "nom": "nom", "voc": "voc", "du": "du", "aor": "aor", "pot": "opt", "med": "", "coll": "collective",
    "abstr": "", "cpd": "", "encl": "clitic", "enclitic": "clitic", "excl": "interj", "disjunctive": "", "copulative": "",
}
SMALL = {"", "&", "and", "or", "(", ")", "?", "or?", "sometimes", "mostly", "usually", "often", "always", "only", "also", "orig", "originally", "later",
         "rarely", "rare", "in", "used", "as", "both", "either", "of", "the", "-˚", "˚-", "—˚", "˚—", "-", "˚", "–", "~", "t", "ep", "a", "base", "form"}


def word_classes(text: str) -> list[str] | None:
    """The tags of a printed label such as "adj.-n." or "m. & nt.", or None when it is no label."""
    tags, known = [], False
    for part in re.split(r"[\s,/;=]+|(?<=\.)-(?=\w)|(?<=[a-z])-(?=\w)", re.sub(r"[()]", " ", text)):
        name = part.strip(".").lower()
        if name in LABELS and (part.endswith(".") or name in ("prefix", "suffix", "particle", "numeral", "enclitic", "adj", "adv", "indecl", "nt", "interj", "m", "f")):
            tags += LABELS[name].split()
            known = True
        elif part.strip(".?") not in SMALL:
            return None
    if not known and not re.search(r"-˚|˚-|\?", text):
        return None
    return list(dict.fromkeys(tags))


@dataclass
class Form:
    text: str                                            # as printed, in lower case
    homonym: str = ""
    tags: list[str] = field(default_factory=list)
    note: str = ""
    starred: bool = False                                # "& *Āvā": a second word that no text has


@dataclass
class Heading:
    forms: list[Form] = field(default_factory=list)      # the headword and its other spellings
    tags: list[str] = field(default_factory=list)
    place: str = ""                                      # "-˚": used as the last part of compounds
    origin: list[str] = field(default_factory=list)      # the text of the square brackets
    remarks: list[str] = field(default_factory=list)
    starred: bool = False
    same: list[str] = field(default_factory=list)        # "Agāriya = agārika": the word it equals


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[‹›«»⟨⟩{}]|\^[^^]*\^", "", text)).strip()


def fold(text: str) -> str:
    """Letters without dots and length, to compare spellings that differ in them."""
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return text.replace("ŋ", "n")


def expand(base: str, part: str) -> str:
    """The word that "˚ika" or "okk˚" stands for beside ``base``: apakāra & ˚ka → apakāraka, avakamati & okk˚ → okkamati."""
    if part.endswith("˚"):
        part = part.strip("˚-– ")
        cut = min(range(1, len(base) + 1), key=lambda end: (distance(fold(base[:end]), fold(part)), distance(base[:end], part), -end))
        return part + base[cut:]
    part = part.strip("˚-– ")
    if part in ("ŋ", "aŋ"):
        return re.sub("[aā]$", "aŋ", base)
    if part == "ka":
        return base[:-2] + part if re.search("[iī]ya$", base) else base + part
    if part in ("ya", "kā") and re.search("[iu]?ka$", base):
        return base[:-2] + part
    if part in ("tā", "tta", "tar", "ttana", "vant", "mant", "ñāṇa"):
        return base + part
    vowel, best, cut = part[0] in "aāiīuūeo", None, len(base)
    for start in range(len(base), -1, -1):
        tail = base[start:]
        if tail and (tail[0] not in "aāiīuūeo" if vowel else fold(tail[0]) != fold(part[0])):
            continue
        score = distance(tail, part) - 0.01 * len(tail)
        if best is None or score < best:
            best, cut = score, start
    return base[:cut] + part


def distance(one: str, two: str) -> int:
    row = list(range(len(two) + 1))
    for i, a in enumerate(one, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(two, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (a != b))
    return row[-1]


WORD = rf"[˚*-]*[{LETTER}'’]+(?:[ -][{LETTER}'’]+)*[˚-]?"


def spellings(text: str, base: str = "") -> list[str]:
    """Every spelling in "Anu(g)gaṇhāti", "Jaṇṇu(ka)", "Avagaṇḍa (-kāraka)", "Kāyūra"."""
    text = plain(text).strip(" ,;:.?")
    found = re.fullmatch(rf"([˚-]*[{LETTER}']+)\(([{LETTER}]+)\)([{LETTER}]*)([˚-]?)", text)
    if found:
        one, optional, two, end = found.groups()
        return [one + two + end, one + optional + two + end]
    if text.startswith("˚") and base or text.endswith("˚") and base and len(base) - len(text) > 1:
        return [expand(base, text)]
    if re.fullmatch("-?[aāiīuū]", text) and len(base) > 1:
        return [expand(base, text)]
    if text.startswith("-") and base and not base.startswith("-"):       # Vossa (-kamma)
        return [base + text]
    return [text]


def head_length(text: str, name: str) -> int:
    """Where the printed headword ends; DSAL's own copy of it drops hyphens and raised numbers."""
    def bare(piece: str) -> str:
        return re.sub(r"\^[^^]*\^?|[\s\-–—.,˚*?<>()&/=\[\]]+", "", piece).lower()

    wanted, end = bare(line(name)), 0
    while bare(text[:end]) != wanted:
        end += 1
        if end > len(text):
            raise ValueError(f"the article does not begin with its headword {name!r}: {text[:60]!r}")
    return end + re.match(r"[˚)]*(?:-?\^[^^]{1,4}\^)?(?:-(?=\s))?", text[end:]).end()


# ---------------------------------------------------------------- the pieces between headword and meaning

SENSE = re.compile(r"[a-d]\.?|[1-9]\.?|⟨[iv]+\.?⟩|lit\.?|fig\.?|temporal|trs\.?|intr\.?|act\.?|pass\.?")
MADE = re.compile(r"""(?:(?:adj|adv|nt|f|m|n|pp|ppr|v)\.\s*)*(?:=\s*\S|orig\.\s|perhaps\s|for\s\S+$|for\s\S+,|metathesis|freq\.\sof
    |(?:Vedic|Sk\.|BSk\.|Ved\.|Ep\.\sSk\.|der\.|fr\.|from|to\s\{|abstr\.?|Caus|Pass\.|Denom|Desid|Intens|Dimin|grd\.?\s(?:of|to)
    |pp\.?\s(?:of|to|fr)|ppr\.?\s(?:of|to|fr)
    |ger\.?\s(?:of|to)|aor\.?\s(?:of|to)|n\.\sag|n\.\sabstr|superl|compar|imper\.?\sof|loc\.?\sof|abl\.?\sof|instr\.?\sof
    |acc\.?\sof|gen\.?\sof|formation|onomat)\b
    |.*\S\+\S|.*\s\+\s)""", re.X | re.I)


def _alternates(text: str, base: str) -> list[Form] | None:
    """Other spellings in "& {˚ika}", "or {ājīvikā} f.?", "also spelt itara", or None if there are none."""
    text = re.sub(REF + r"|\(.*?\)|v\. l\. (?:[BSCT]{1,2}\.? ?)*", "", text)
    if re.match(r"(?:see|cp\.|v\. l\.)", text.strip()):
        return None
    out = []
    marked = re.findall(r"\{([^{}]*)\}", text)
    if marked:
        for piece in re.finditer(r"\{([^{}]*)\}([^{}]*)", text):
            before = text[:piece.start()]
            if re.search(r"(?:\bunder|\bsee|\bcp\.|\bfr\.|=|\bof|\bfrom)\s*$", before):
                continue
            for word in re.split(r"\s*(?:&|,|\bor\b|\band\b)\s*", piece.group(1)):
                out += _form(word, base, piece.group(2))
        return out or None
    text = re.sub(r"^\s*(?:&|or|and|also|also as|better|besides|sometimes|occasionally|freq\.|so|sic)\b\.?\s*|\s*(?:q\. ?v\.|"
                  r"\?|etc\.)", " ", " " + text).strip(" ,;.&?=")
    text = re.sub(r"^(?:spelled|spelt|sometimes|occasionally|as)\s+", "", text)
    label = re.search(r"\s((?:nt|f|m|adj|adv)\.\??)$", text)
    words = re.split(r"\s*(?:&|,|\bor\b|\band\b)\s*", text[:label.start()] if label else text)
    for word in words:
        if not re.fullmatch(rf"[˚-]?[{LETTER}']+(?:\([a-z]+\))?[˚-]?", word) or word in ("pannā",):
            return None
        if "˚" not in word and distance(word.strip("˚-").lower(), base) > max(3, len(base) // 2 + 1):
            return None
        out += _form(word, base, label.group(1) if label else "")
    return out or None


def _form(word: str, base: str, after: str = "") -> list[Form]:
    starred, word = word.strip().startswith("*"), word.strip(" .,;:?*")
    if not re.search(rf"[{LETTER}]", word) or word.endswith("˚") and word.startswith("˚") or " " in word:
        return []
    tags = word_classes(re.match(r"\s*\(?((?:(?:nt|f|m|n|adj|adv|indecl)\.[\s&-]*)*)", after).group(1)) or []
    return [Form(text.lower(), tags=tags, starred=starred) for text in spellings(word, base)]


def read_heading(text: str, name: str) -> tuple[Heading, str]:
    """(what stands before the meaning, the rest of the article). ``text`` has REF in place of references."""
    end = head_length(text, name)
    printed, rest = text[:end], text[end:].strip()
    if "[" in printed:                                   # DSAL's headword swallowed the bracket: Tāḷa¹ [taḍ
        cut = printed.index("[")
        printed, rest = printed[:cut].strip(), printed[cut:].replace("[ ", "[") + text[end:]
        rest = re.sub(rf"^\[(?!ụda)(\*?[{LETTER}]+(?:\^\d\^)?)", r"[{\1}", rest)              # the root is in bold type
    out = Heading(starred=printed.startswith("*"))
    _printed_head(printed, out)
    base = out.forms[0].text.strip("-˚")
    if unopened := re.match(r"(?:[^\[\](){}—;]|\{[^{}]*\}){2,90}\]\s", rest):           # Abhipucchati Sk. abhipṛcchati] to ask
        out.origin.append(rest[:unopened.end() - 2].strip())
        rest = rest[unopened.end():]
    while True:
        rest = _smooth(rest.lstrip(" ,;"))
        rest = re.sub(r"^&\s(˚\S+)(?=\s[(\[])", r"& {\1}", rest)
        rest = re.sub(rf"^{REF},?\s*(?=&\s\{{[^{{}}]*\}}\s*[(\[])", "", rest)
        bold = re.match(r"(?:&|or|and|also)?\s*\{\s*(?:(?:&|or|and|also)\s+)?([^{}]+)\}(?=\s*[\[(,&]|\s*$)", rest)
        if rest.startswith("("):
            open_label = re.match(r"\(((?:(?:adj|nt|m|f|n|adv|indecl)\.[?\s&-]*(?:or |and )?)+)(?=\[|\( ?-?˚)", rest)
            close = open_label.end() if open_label else closing_any(rest)
            if close < 0:
                out.remarks.append("bracket not closed")
                break
            inner = open_label.group(1) if open_label else rest[1:close - 1].strip()
            tags = word_classes(inner)
            if SENSE.fullmatch(inner):
                break
            if tags is not None:
                out.tags += [tag for tag in tags if tag not in out.tags]
                out.place = "˚-" if "˚-" in inner and "-˚" not in inner else "-˚" if "-˚" in inner else out.place
            elif re.match(r"(?:f\.\s*)?(?:f|m|nt|pl)\.\s*[-˚]\S+$", inner):   # (adj.) (f. -sī): not another spelling
                out.remarks.append(inner)
            elif MADE.match(inner) and not re.match("&|or ", inner):
                out.origin.append(inner)
            elif found := _alternates(inner, base):
                out.forms += [form for form in found if form.text not in [known.text for known in out.forms]]
            elif re.match(r"(?:see|cp\.|v\. l|in |q\. v|e\. g|so |sic|also|thus|usually|always|BB|Nd|Vin)|^" + REF, inner):
                out.remarks.append(inner)
            elif rest[close:].lstrip().startswith("["):      # Āvedhika (adj. f. scil. pannā) [origin]
                out.remarks.append(inner)
                if found := re.match(r"(?:(?:adj|adv|nt|f|m|n|pp|v)\.\s*)+", inner):
                    out.tags += [tag for tag in word_classes(found.group(0)) or [] if tag not in out.tags]
            else:
                break
            rest = rest[close:]
        elif rest.startswith("["):
            close = closing_any(rest)
            if close < 0:
                out.remarks.append("bracket not closed")
                break
            out.origin.append(rest[1:close - 1].strip())
            rest = rest[close:]
        elif bold and re.match(r"&|(?:or|and|also)\b|\{\s*(?:&|or|and|also)\s", rest):
            for word in re.split(r"\s*(?:&|,|\bor\b|\band\b)\s*", bold.group(1)):
                out.forms += _form(word, base, rest[bold.end():])
            rest = rest[bold.end():]
            if {"m", "f", "n"} & set(out.tags) and out.forms[-1].tags:       # Vicāraṇā (f.) & {vicāraṇa} (nt.): of the second only
                rest = re.sub(r"^\s*\((?:(?:nt|f|m|n)\.[\s&-]*)+\)", "", rest)
        elif found := re.match(r"((?:(?:adj|adv|nt|f|m|n|pp|indecl)\.\s*)+)(?=[\[(])", rest):
            out.tags += [tag for tag in word_classes(found.group(1)) or [] if tag not in out.tags]
            rest = rest[found.end():]
        else:
            break
    rest = rest.strip().lstrip(".:;, ")
    if not out.origin:
        rest = _later_origin(rest, out)
    last = out.forms[-1]
    if "f" in out.tags and not {"m", "n"} & set(out.tags) and short_beside(out.forms[0].text, last.text):      # "Lāja & Lājā (f.)": of the second only
        last.tags = last.tags or out.tags
        out.tags = [tag for tag in out.tags if tag != "f"]
    return out, rest


def short_beside(word: str, other: str) -> bool:
    """Whether a word ends in short a and the other one does not: phalika beside phalikā, which alone is a feminine."""
    return word.endswith("a") and not other.endswith("a")


def _smooth(rest: str) -> str:
    """Irregular print between headword and bracket, brought to the regular form."""
    rest = re.sub(r"^(?:&|or)\s\((?:in verse|poet\.|freq\.|older|in cpds\.|Caus\.|more commonly|spurious)\)\s(?=\{)", "& ", rest)
    rest = re.sub(rf"^(?:&|or)\s\(?([{LETTER}]+)\)?(?:\^\d\^)?(?=\s(?:\((?:f|m|nt|adj)\.\)|\[))", r"& {\1}", rest)       # & mūsikā (f.) [
    rest = re.sub(r"^(?:or|and)\s(?=\{[^{}]+\}\s(?:[(\[—]|the\s))", "& ", rest)
    return re.sub(r"^(?:v\. irreg\.|Epic|fr\.|\?\)|\(-\)|adj\.\)|--)\s*(?=[\[(])", lambda m: "(adj.) " if m.group(0).startswith("adj") else "", re.sub(r"^\(adj:\)|^‹\(adj\.\)›", "(adj.)", rest))


ORIGIN = re.compile(r"\[(?=\s*(?:=\s*)?(?:(?:fr|der|pp|Cp|cp|etym|Etym|Deriv|Med|Denom|onomat|abstr|n|f|a|an|for|to|of|prob|"
                    r"perhaps|dialectical|dial|also)\b|(?:B\. ?|Class\. |Epic |cp\. )?(?:Sk|BSk|Vedic|Ved)\b|\*|[^\[\]]*\+))")


def _later_origin(rest: str, out: Heading) -> str:
    """"1. [= Sk. apadāna] removing — 2. [= Sk. avadāna] advice", or a bracket after the meaning."""
    numbered = list(re.finditer(r"(?:^|(?<=— ))(?:— )?(\d)\. (?=\[)", rest))
    if numbered:
        for found in reversed(numbered):
            close = closing_any(rest, found.end())
            if close > 0:
                out.origin.insert(0, f"({found.group(1)}) " + rest[found.end() + 1:close - 1].strip())
                rest = rest[:found.end()] + rest[close:].lstrip()
        return rest
    found = ORIGIN.search(rest)
    if found and found.start() < 130 and not re.search(r"[{};—]| at " + REF, rest[:found.start()]):
        close = closing_any(rest, found.start())
        if close > 0:
            out.origin.append(rest[found.start() + 1:close - 1].strip())
            rest = (rest[:found.start()].rstrip() + " " + rest[close:].lstrip()).strip()
    return rest


def _printed_head(printed: str, out: Heading) -> None:
    text = printed.strip().lstrip("*").strip()
    text = re.sub(r"^-- ", "-", text)
    text = re.sub(r"(?<=\w)\.(?= )|(?<=\w)\.$", "", text)
    base = ""
    inside = re.search(r"\s\(([^)]*)\)$", text)                      # Ogāhati (ogāheti)
    pieces = [text]
    if inside:
        pieces = [text[:inside.start()], *re.split(r"\s*[&,]\s*", inside.group(1).strip(" &"))]
    for piece in pieces:
        piece, *same = re.split(r"\s*=\s*", piece)
        out.same += [re.split(";", word)[0].strip().lower() for word in same]
        for word in re.split(r"\s*(?:&|,|(?<=ñ)a\. )\s*", piece):
            homonym = re.search(r"\^(\d)\^", word)
            word = re.sub(r"\^[^^]*\^?", "", word).strip(" .;:?")
            if not re.search(rf"[{LETTER}]", word):
                continue
            for spelling in spellings(word, base):
                spelling = spelling.lower()
                if spelling not in [form.text for form in out.forms]:
                    out.forms.append(Form(spelling, homonym.group(1) if homonym else ""))
            base = base or out.forms[0].text
