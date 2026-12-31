"""What Gwynn's italic labels say: word class, register, subject field, relations to other words, remarks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import parse

# Word classes and grammar. "det." is Gwynn's "determinative": this, that, which, so much …
GRAMMAR = {
    "n": ["noun"], "noun": ["noun"], "pl": ["pl"], "sing": ["sg"], "singular": ["sg"], "collective": ["collective"],
    "adj": ["adj"], "adjvl": ["adj"], "adv": ["adv"], "advbl": ["adv"], "advl": ["adv"],
    "v": ["verb"], "vb": ["verb"], "v.i": ["verb", "intr"], "v.t": ["verb", "tr"], "t": ["verb", "tr"],
    "impersonal": ["impersonal"], "imper": ["impersonal"], "auxiliary": ["auxiliary"], "defective": [],
    "pron": ["pron"], "pronom": ["pron"], "personal": ["personal"], "reflexive": ["refl"], "possessive": ["poss"],
    "interrog": ["interr"], "det": ["demonstrative"], "demon": ["demonstrative"], "demonstrative": ["demonstrative"],
    "interj": ["interj"], "conj": ["conj"], "conjunction": ["conj"], "p.p": ["postp"], "clitic": ["clitic"], "particle": ["part"],
    "suffix": ["suffix"], "prefix": ["prefix"], "onom": ["onomatopoeia"], "hon": ["honorific"], "honorific": ["honorific"],
}
# Register: tag of the repository, and the word that stands in a gloss when only some meanings have it.
REGISTER = {
    "class": ("formal", "classical"), "literary": ("formal", "literary"), "formal": ("formal", "formal"),
    "colloq": ("colloquial", "colloquial"), "colleq": ("colloquial", "colloquial"), "slang": ("informal", "slang"),
    "dial": ("dialectal", "dialectal"), "dialectal": ("dialectal", "dialectal"), "obs": ("archaic", "obsolescent"),
    "archaic": ("archaic", "archaic"), "obsolete": ("archaic", "obsolete"), "poet": ("poetic", "poetical"),
    "fig": ("figurative", "figuratively"), "lit": ("", "literally"),
}
FIELDS = {
    "sci": "science", "scientific": "science", "gram": "grammar", "maths": "mathematics", "med": "medicine", "chem": "chemistry",
    "ling": "linguistics", "astrol": "astrology", "astron": "astronomy", "phys": "physics", "phvs": "physics", "bot": "botany",
    "biol": "biology", "polit": "politics", "legal": "law", "zool": "zoology", "admin": "administration", "econ": "economics",
    "theat": "theatre", "mil": "military", "journ": "journalism", "geog": "geography", "geol": "geology", "geom": "geometry",
    "met": "meteorology", "vet": "veterinary medicine", "entom": "entomology", "music": "music",
}
ATOM = re.compile(r"\s*(?:,|;|\.|/|\band\b|\bor\b)*\s*(p\.p|v\.\s?i|v\.\s?t|[A-Za-z]+)(?![\w'-])\.?")

# Relations. The first pattern that fits the words before "of" decides.
FORM = r"(?:variant forms?|forms?|variants?|variation|corruption|contraction|alt|dial)"
VARIANT = re.compile(
    r"^(?P<kind>(?:(?:alt|alternative|variant|dial|dialectal|class|classical|colloq|colloquial|literary|obs|obsolete|archaic|substandard|"
    r"corrupt|contracted|abbreviated|stylistic|informal|another|other|bookish|modern|mod|honorific|emphatic|intensive|adj|is a|and)\.?\s*)*"
    rf"{FORM}\.?) (?:of|from of)$"
)
INFLECTIONS = [
    (r"(?:irregular )?past\.? participle", ["pp"]), (r"past vbl\. ?adj\.?", ["pret", "participle", "relative"]),
    (r"fut\. ?vbl\. ?adj\.?", ["fut", "participle", "relative"]), (r"neg\. ?vbl\. ?adj\.?", ["neg", "participle", "relative"]),
    (r"(?:irregular )?vbl\. ?adj\.?", ["participle", "relative"]), (r"relative participle", ["participle", "relative"]),
    (r"present participle", ["pres", "participle"]), (r"(?:neg\.|negative) participle", ["neg", "participle"]),
    (r"conditional (?:form|participle)", ["conditional"]), (r"concessive form", ["concessive"]),
    (r"imperative sing\. and infinitive", ["impv", "inf"]), (r"imperative pl\. and polite sing\.", ["impv"]),
    (r"irregular impersonal form", ["impersonal"]), (r"dial\. pl\.", ["pl", "dialectal"]),
    (r"(?:dial\. )?forms of the infinitive, imperative sing\. and past participle", ["dialectal"]),
    (r"(?:a form of the |irregular )?imperative(?: sing\.)?(?: pl\.)?", ["impv"]), (r"infinitive", ["inf"]), (r"optative", ["opt"]),
    (r"irregular impersonal present indicative", ["pres", "3sg"]), (r"3rd per\. sing\. neg\. tense", ["neg", "3sg"]),
    (r"irregular 3rd per\. sing\. neuter", ["3sg"]),
    (r"(?:genitive|gen\.)(?: case)?", ["gen"]), (r"dative(?: case)?", ["dat"]), (r"(?:abl\.|ablative)(?: case)?", ["abl"]),
    (r"(?:obs\. |obsolete )?locative(?: case)?", ["loc"]), (r"vocative(?: case)?", ["voc"]), (r"oblique (?:form|stem)", ["obl"]),
    (r"accusative(?: case)?", ["acc"]), (r"(?:class )?(?:n\. ?)?(?:pl\.|plural)", ["pl"]),
]
DERIVATIONS = [(r"causative", ["caus"]), (r"transitive", ["tr"]), (r"vbl\. ?n\.", ["noun"])]

EXPANSIONS = [
    (r"\bvbl\. ?ns\.", "verbal nouns"), (r"\bvbl\. ?n\.", "verbal noun"), (r"\bvbl\. ?adjs\.", "verbal adjectives"),
    (r"\bvbl\. ?adj\b\.?", "verbal adjective"),
    (r"\badjvl\.", "adjectival"), (r"\badvb?l\.", "adverbial"), (r"\binterj\.", "interjection"), (r"\bhab\.", "habitual"), (r"\bpast\. ", "past "),
    (r"\bmasc\.", "masculine"), (r"\bfem\.", "feminine"), (r"\bvbl\.", "verbal"), (r"\badjs\.?", "adjectives"),
    (r"\badvs\.", "adverbs"), (r"\bvbs\.?", "verbs"), (r"\badj\b\.?", "adjective"), (r"\badv\b\.?", "adverb"), (r"\bvb\b\.?", "verb"),
    (r"\bn\./pron\./vb\./adv\.", "noun, pronoun, verb or adverb"), (r"\bpron\b\.?", "pronoun"), (r"\bpronom\.", "pronominal"),
    (r"\bpers\.", "personal"), (r"\binterrog\.", "interrogative"), (r"\bdemon\.", "demonstrative"), (r"\bdet\.", "determinative"),
    (r"\bneg\.?(?=\s)", "negative"), (r"\bp\.p\b\.?", "postposition"), (r"\bv\.i\b\.?", "intransitive verb"), (r"\bv\.t\b\.?", "transitive verb"),
    (r"\bn\.", "noun"), (r"\bhon\. ?pl\b\.?", "honorific plural"), (r"\bpl\b\.?", "plural"), (r"\bsing\b\.?", "singular"),
    (r"\bper\.", "person"), (r"\bfut\.", "future"), (r"\bindef\.", "indefinite"), (r"\babl\.", "ablative"), (r"\bdat\b\.?", "dative"),
    (r"\bmod\b\.?", "in modern usage"), (r"\bclass\b\.?", "classical"), (r"\bcolloq\b\.?", "colloquial"), (r"\bdial\b\.?", "dialectal"),
    (r"\bobs\b\.?", "obsolescent"), (r"\bpoet\b\.?", "poetical"), (r"\bfig\b\.?", "figurative"), (r"\blit\b\.?", "literally"),
    (r"\balt\b\.?", "alternative"), (r"\bgen\.", "generally"), (r"\besp\.", "especially"), (r"\bconstr\b\.?", "constructions"),
    (r"\bref\.", "reference"), (r"\bsug\b\.?", "suggesting"), (r"\bEng\b\.?", "English"), (r"\bjourn\b\.?", "journalism"),
]


# Italic words that are themselves the definition: plant names, foreign terms.
DEFINING = set("""
acacia arabica|acacia concinna|acacia suma or prosopis spicigera|achyranthes aspera|aconitum ferox|agave americana|alternanthera sessilis
amorphallus campanulatus|aristida setacea|aristolochia indica|artemisia indica|bauhinia racemosa|bryonia scabrella|calatropis gigantea
calophyllum longifolium|cardia dichotoma|carissa carandas|cassia alata|cassia auriculata|cassia marginata|citrus medica|cocculus villosus
corchorus olitorius|cyperus sp, aristida sp|enterolobium saman|euphorbia antiquorum|euphorbia tirucalli|hibiscus rosa sinensis|hyperanthera moringa
jatropha curcas|leucas aspera|mimosops elengi|mirabilis jalapa|ocymum sanctum|oxalis corniculata|panicum italicum|phaseolus trilobus
phyllanthus emblica|pisonia aculeata|plectronia parviflora|plumeria|portulaca oleracea|rumex aponogeton|sesbania sp|shoria tumbaggaria|solanum nigrum
terminalia bellerica|terminalia tomentosa|toddalia aculeata|vitis quadrangularis|ex officio|de jure|ni|rajas|sattwa|tamas
""".strip().replace("\n", "|").split("|"))


@dataclass
class Relation:
    kind: str                       # same, see, cf, variant, inflection, derivation
    words: list[tuple[str, str]]    # (roman, homonym number)
    tags: list[str] = field(default_factory=list)
    text: str = ""                  # Gwynn's words, written out: "past participle of"
    sense: str = ""


@dataclass
class Statement:
    tags: list[str] = field(default_factory=list)
    register: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)
    lead: str = ""                  # the beginning of the definition: "suggesting", "expressive of"


def expand(text: str) -> str:
    """Gwynn's abbreviations written out."""
    for pattern, full in EXPANSIONS:
        text = re.sub(pattern, full, text)
    return text


def cited(sense: re.Match | None) -> str:
    """ "sense I. 3" → "sense I 3"."""
    return re.sub(r"\b([IV]+)\.\s*", r"\1 ", sense.group(1)).strip(" .") if sense else ""


def target_words(text: str) -> list[tuple[str, str]]:
    out = []
    for match in parse.WORD.finditer(text):
        homonyms = ",".join(re.findall(parse.SUP, match.group(0)))
        listed = [w for w in re.split(r"\s*,\s+", match.group(1).strip(" ,.")) if w]
        out += [(w, homonyms if n == len(listed) - 1 else "") for n, w in enumerate(listed)]
    return out


def add(items: list[str], new: list[str]) -> None:
    items += [x for x in new if x and x not in items]


PIECE = re.compile(rf"\s*([(\[])?\s*{parse.ITALIC}\s*([)\]])?\s*[.,;:]*\s*([)\]])?[.,;:]*\s*")
CLOSED = re.compile(
    r"\s*\b(?:signifying|denoting|denotes|connoting|means|(?:with|in|conveying|to denote|gives) the meaning(?: of)?|(?<!of )(?<!to the )(?<!of the )meaning)$"
)
OPEN = re.compile(
    r"\b(?:sug|suggesting|of|to|by|as|with|expressing|expressive of|like|indicating|for|in|either|implying|conveying|the|a|an|and|or|is|are|"
    r"(?:in|only in) (?:the|a) (?:phrases?|expressions?|compounds?|form)|sense|than|such as|denote|express|include|following)\.?$"
)
LITERALLY = re.compile(r"[.,;]?\s*\b(?:meaning )?literally$")
# These only announce the examples that follow.
ANNOUNCE = re.compile(
    r"^(?:(?:other |various )?(?:idiomatic|literary|fig\.|figurative|ironical)? ?(?:usages?|uses?|expressions?)|meaning|same meanings|as in|for example|e\.g|"
    r"idiomatic usages are many and various and include the following|examples of other idiomatic usages are)$"
)


def read(text: str, defined: bool) -> Statement:
    """Read the statement that opens a meaning; ``defined`` says whether a definition follows it."""
    out, at, remark = Statement(), 0, ""
    while match := PIECE.match(text, at):
        label, at = tidy(match.group(2)), match.end()
        after = text[match.end(2) + 1 : at]
        end = parse.words(text, at)
        targets = target_words(text[at:end])
        words, at = text[at:end], end
        between = re.compile(r"\s*[.,;:]*\s*").match(text, at)
        at = between.end()
        sense = parse.SENSE.match(text, at) if targets else None
        if sense:
            at = sense.end()
        rest = label if remark else atoms(label, out)
        if targets and (split := re.match(r"(.+?)\s*[;,.]\s*(see also|see|cf|same as)\.?$", rest)):
            remark, rest = f"{remark}{split.group(1)}; ", split.group(2)
        if targets and relation(rest, targets, out, cited(sense)):
            continue
        last = at >= len(text)
        if not rest and not (remark and targets):
            continue
        if not targets and last and ANNOUNCE.match(rest):
            continue
        if not targets and last and defined and not match.group(1):
            if CLOSED.search(rest):
                remark += CLOSED.sub("", rest)
                continue
            if OPEN.search(rest):
                out.lead = expand(rest)
                continue
        remark += (match.group(1) or "") + rest + (after if after.strip() else " ") + (words + between.group(0) if targets else "")
    remark = re.sub(r"\s+", " ", expand(remark)).replace(".,", ",").replace(" ,", ",").strip(" ,.;:")
    remark = re.sub(r"[.,;]\s*(?:(?:some )?examples are|e\.g)$|\s*\b(?:signifying|denoting)$", "", remark)
    if defined and not out.lead and (hidden := LITERALLY.search(remark)):
        remark, out.lead = remark[: hidden.start()], "(literally)"
    if remark in DEFINING:
        out.lead = re.sub(r"\bsp\b", "sp.", remark) + ("," if defined else "")
    elif remark and not ANNOUNCE.match(remark):
        out.remarks.append(balanced(remark))
    return out


def balanced(text: str) -> str:
    """Without a bracket at the end that closes nothing, or a pair around the whole."""
    if text.endswith(")") and text.count(")") > text.count("("):
        return text.rstrip(")").rstrip()
    if text.startswith("(") and (text.endswith(")") and "(" not in text[1:] or ")" not in text):
        return text[1:].removesuffix(")")
    return text


def tidy(label: str) -> str:
    """One space after each full stop, except inside v.i., p.p., s.o. and the like."""
    return re.sub(r"\s+", " ", re.sub(r"(?<=[a-z]{2})\.(?=[A-Za-z])|(?<=\bn)\.(?=[a-z]{2})", ". ", label)).strip()


def atoms(label: str, out: Statement) -> str:
    """Take the known abbreviations off the front of a label and return the rest."""
    at = 0
    while match := ATOM.match(label, at):
        word = match.group(1).replace(" ", "")
        following = label[match.end() :].strip()
        if word == "gen" or (word in PLAIN and re.match(r"(?:term|title|mode|greeting|form|clitic\b.*\bof address)\b", following)):
            break
        if re.match(rf"(?:(?:{KINDS})\.? )*(?:{FORM}|case|pl\.|plural)?\.? ?(?:of|from of)$", label[match.start() :].strip(" ,.;")) and word in VARIABLE:
            break
        if word in GRAMMAR:
            add(out.tags, GRAMMAR[word])
        elif word == "phrase" and out.tags:
            add(out.tags, ["multiword-expression"])
        elif word in REGISTER:
            add(out.register, [REGISTER[word][1]])
        elif word in FIELDS:
            add(out.fields, [FIELDS[word]])
        else:
            break
        at = match.end()
    return re.sub(r"^(?:and|or)\b\s*", "", label[at:].strip(" ,;.")).strip()


PLAIN = {"formal", "literary", "honorific", "personal", "defective", "suffix", "prefix", "particle", "noun"}
VARIABLE = {"class", "colloq", "dial", "dialectal", "obs", "obsolete", "literary", "archaic", "adj", "pl", "imper"}
KINDS = "alt|alternative|variant|dial|dialectal|class|classical|colloq|literary|obs|obsolete|substandard|corrupt|emphatic|honorific|locative|and|adj"


def relation(label: str, targets: list[tuple[str, str]], out: Statement, sense: str) -> bool:
    label = label.strip(" .,;")
    if re.fullmatch(r"same as", label):
        out.relations.append(Relation("same", targets, sense=sense))
    elif re.fullmatch(r"see|see also", label):
        out.relations.append(Relation("see", targets, sense=sense))
    elif re.fullmatch(r"cf", label):
        out.relations.append(Relation("cf", targets, sense=sense))
    elif match := VARIANT.match(label):
        kind = match.group("kind")
        for word, (tag, name) in REGISTER.items():
            if re.search(rf"\b{word}\b", kind):
                add(out.register, [name])
        if re.search(r"substandard|corrupt", kind):
            add(out.register, ["substandard"])
        out.relations.append(Relation("variant", targets, text=expand(label), sense=sense))
    else:
        for pattern, tags in INFLECTIONS:
            if re.fullmatch(rf"{pattern} of", label):
                out.relations.append(Relation("inflection", targets, tags, expand(label), sense))
                return True
        for pattern, tags in DERIVATIONS:
            if re.fullmatch(rf"{pattern} of", label):
                out.relations.append(Relation("derivation", targets, tags, expand(label), sense))
                return True
        return False
    return True
