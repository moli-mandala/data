"""The grammatical label of a form ("3rd pl. aor.", "Caus. II.", "grd. (q. v.)"): tags, words for the note, and whether
the form is an inflected form of the headword or a verb, noun or adjective derived from it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from heading import fold
from markup import LETTER

WORDS = {                                                # label → (tags, name, kind)
    "pp": ("pp", "past participle", "verb form"), "ppr": ("participle pres", "present participle", "verb form"),
    "pte": ("participle", "participle", "verb form"), "grd": ("participle fut pass", "gerundive", "verb form"), "ger": ("ger", "gerund", "verb form"), "inf": ("inf", "infinitive", "verb form"), "infin": ("inf", "infinitive", "verb form"),
    "aor": ("aor", "aorist", "tense"), "fut": ("fut", "future", "tense"), "pres": ("pres", "present", "tense"), "praes": ("pres", "present", "tense"),
    "pret": ("pret", "preterite", "tense"), "praet": ("pret", "preterite", "tense"), "pot": ("opt", "potential", "tense"), "opt": ("opt", "optative", "tense"),
    "imper": ("impv", "imperative", "tense"), "cond": ("conditional", "conditional", "tense"), "condit": ("conditional", "conditional", "tense"),
    "perf": ("perfect", "perfect", "tense"),
    "caus": ("caus", "causative", "voice"), "causative": ("caus", "causative", "voice"), "causatives": ("caus", "causative", "voice"),
    "pass": ("pass", "passive", "voice"), "passive": ("pass", "passive", "voice"), "denom": ("denom", "denominative", "voice"),
    "desid": ("desiderative", "desiderative", "voice"), "des": ("desiderative", "desiderative", "voice"), "intens": ("intensive", "intensive", "voice"),
    "med": ("", "middle", "manner"), "act": ("", "active", "manner"), "ind": ("", "indicative", "manner"), "neg": ("neg", "negative", "manner"),
    "poet": ("poetic", "poetic", "manner"), "vedic": ("", "Vedic", "manner"), "trs": ("tr", "transitive", "manner"),
    "nom": ("nom", "nominative", "case"), "voc": ("voc", "vocative", "case"), "acc": ("acc", "accusative", "case"), "gen": ("gen", "genitive", "case"),
    "dat": ("dat", "dative", "case"), "instr": ("instr", "instrumental", "case"), "abl": ("abl", "ablative", "case"), "loc": ("loc", "locative", "case"),
    "sg": ("sg", "singular", "number"), "sing": ("sg", "singular", "number"), "pl": ("pl", "plural", "number"), "plur": ("pl", "plural", "number"),
    "f": ("f", "feminine", "gender"), "fem": ("f", "feminine", "gender"), "nt": ("n", "neuter", "gender"), "n": ("n", "neuter", "gender"), "m": ("m", "masculine", "gender"),
    "adj": ("adj", "adjective", "word"), "adv": ("adv", "adverb", "manner"), "compar": ("", "comparative", "word"), "superl": ("", "superlative", "word"),
    "abstr": ("", "abstract noun", "word"), "ag": ("", "agent noun", "word"),
    "verb": ("verb", "compound verb", "word"), "noun": ("noun", "compound noun", "word"), "cpd": ("", "compound", "word"),     # by hand: manasikaroti under mano
    "der": ("", "derivative", "word"),
    "1st": ("first-person", "first person", "person"), "2nd": ("second-person", "second person", "person"), "3rd": ("third-person", "third person", "person"),
}
FINITE = ["manner", "voice", "person", "number", "tense", "verb form", "gender", "case", "word"]
NOMINAL = ["manner", "voice", "tense", "verb form", "gender", "case", "number", "word"]
# a form with one of these means something else than its headword
SHIFTING = {"caus", "causative", "causatives", "pass", "passive", "denom", "desid", "des", "intens", "abstr", "ag", "compar", "superl", "neg", "der"}


@dataclass
class Label:
    tags: list[str] = field(default_factory=list)
    name: str = ""                                       # "third person plural aorist"
    derived: bool = False
    shifted: bool = False                                # its meaning is not the headword's
    parts: list[str] = field(default_factory=list)


def tokens(label: str) -> list[str]:
    label = re.sub(r"\[.*?\]|\((?!-˚|adv|as adv|used as adv|nt)[^()]*\)|\(.*$", " ", re.sub(r"\((?:as |used as )?(adv)\.?[^()]*\)", r" \1. ", label))
    label = re.sub(r"\b([123])(?:st|nd|rd|\.)?(?=\s*(?:sg|pl|med|pret|aor|$))", lambda m: {"1": "1st", "2": "2nd", "3": "3rd"}[m.group(1)], label)
    found = [word.lower() for word in re.findall(r"[A-Za-z0-9]+", label)]
    if "2nd" in found and "caus" in found and "sg" not in found and "pl" not in found:       # "2nd Caus."
        found.remove("2nd")
    return [word for word in dict.fromkeys(found) if word in WORDS]


def read_label(label: str, before: list[str] = (), joined: bool = True) -> Label:
    """``before`` are the parts of the label printed before this one, which "aor. {vedi}, 3rd pl. {vedisuŋ}" does not repeat;
    ``joined`` tells whether both stand in one statement."""
    parts = tokens(label)
    kinds = {WORDS[part][2] for part in parts}
    earlier = {WORDS[part][2]: part for part in before}
    if kinds and kinds <= {"person", "number", "manner"} and "person" in kinds:
        parts = [part for part in before if WORDS[part][2] in ("tense", "voice")] + parts
        if "number" not in kinds:                                         # "1st sg. {bhavāmi}; 2nd {bhavasi}"
            parts.append(earlier.get("number", "sg") if "person" in earlier else "sg")
    elif joined and kinds == {"manner"} and parts[0] in ("med", "act") and "tense" in earlier:       # "fut. 3rd sg. {hessati} & med. {hessate}"
        parts = [part for part in before if WORDS[part][2] in ("tense", "voice")] + parts
    elif joined and kinds and kinds <= {"gender", "case", "number"} and "verb form" in earlier:      # "ppr. {bhavanto}, f. {hontī}"
        parts = [part for part in before if WORDS[part][2] in ("verb form", "voice")] + parts
    elif joined and kinds == {"number"} and "tense" in earlier:                                      # "aor. {muñci}; pl. {muñciŋsu}"
        parts = [part for part in before if WORDS[part][2] in ("tense", "voice")] + parts
    kinds = {WORDS[part][2] for part in parts}
    if not parts:
        return Label()
    person = next((part for part in parts if WORDS[part][2] == "person"), "")
    number = next((WORDS[part][0] for part in parts if WORDS[part][2] == "number"), "")
    tags = []
    for part in parts:
        if part == person:
            tags.append(person[0] + number if number else WORDS[part][0])
        elif not (person and WORDS[part][2] == "number"):
            tags += WORDS[part][0].split()
    if "f" in tags and "abstr" in parts or "n" in tags and "abstr" in parts:
        tags = ["noun", *tags]
    order = FINITE if person else NOMINAL
    words = sorted((part for part in parts if part != "adv" or len(parts) == 1), key=lambda part: order.index(WORDS[part][2]))
    name = " ".join(WORDS[part][1] for part in words) + (" used as adverb" if "adv" in parts and len(parts) > 1 else "")
    derived = bool(kinds & {"voice", "word"}) and not kinds & {"tense", "verb form", "person", "case"}
    return Label(list(dict.fromkeys(tags)), name, derived, bool(SHIFTING & set(parts)), parts)


SUFFIXES = {"tara", "tama", "tā", "tta", "to", "vant", "mant", "so"}
WORD = re.compile(rf"\*?[{LETTER}]+(?:-[{LETTER}]+)*")
SAM = ("sam", "san", "sañ", "saṇ", "saŋ")


def complete(head: str, part: str) -> str:
    """The word that "˚gantvā" under upagacchati or "˚issati" under nikkhamati stands for, or "" if it is not clear."""
    part, head = part.strip("˚-").replace("-", ""), head.strip("˚-*")
    if not part or not head:
        return ""
    verb = re.search("[aāeiou]ti$", head)
    stem = head[:verb.start()] if verb else re.sub("[aāiīuūo]$", "", head)
    if part == "ŋ":
        return stem + ("aŋ" if head[-1] in "aā" else head[-1] + "ŋ") if head[-1] in "aāiu" else ""
    if part in SUFFIXES:
        return head + part
    if part == "māna" and verb:
        return head[:-2] + part
    if re.match("y?ik", part) and head.endswith("aka"):                  # dāyaka: ˚ikā, sahāyaka: ˚yikā
        return head[:-3] + part.lstrip("y")
    if re.fullmatch("[^aeiou][īā]", part) and head.endswith(part[0] + "a"):       # abhisajjana: ˚nī
        return head[:-1] + part[1]
    if part == head[-1] + "ī":                                            # sukhin: -nī
        return head + "ī"
    folded, start = fold(head), fold(part)
    ending = verb.start() if verb else len(head)
    if part[0] in "aāâiîīuūûeoôê":
        for length in (4, 3, 2):                                         # accha: ˚odikā has no "od" to join
            place = folded.rfind(start[:length]) if len(part) > length else -1
            if 0 < place < ending and not folded[place:].startswith("ati"):
                return head[:place] + part
        return stem + part
    for length in (3, 2):
        place = folded.rfind(start[:length], 0 if length == 3 and len(start) > 2 else 1)            # kaṇeru: ˚kā
        if place >= 0:
            return head[:place] + part
    places = [index for index in range(1, ending) if folded[index] == start[0] and (folded[index - 1] in "aiueo" or head[:index].endswith(SAM))]
    if places and verb:
        return head[:places[0 if part[1:2] == part[0] else -1]] + part   # patiṭṭhahati: ˚ṭṭhahissati
    if verb and (doubled := [index for index in range(1, ending) if folded[index] == start[0]]):
        return head[:doubled[0]] + part
    return "" if verb else head + part


def whole(head: str, printed: str, ending: bool = False) -> list[tuple[str, str]]:
    """The words that a printed form stands for, each with its raised number: "˚gantvā", "bhuñj-iŋ", "sanghaṭ(ṭ)ita",
    "ukkaṭṭha. — ukkaŋseti" (the first only). ``ending`` says that endings may follow the label, as in "f. -inī"."""
    text = re.split(r"\. — |=| \(=", printed)[0]
    text = re.sub(r"^(?:II\.|mā)\s", "", text).strip(" ,;.:")
    if text.count("(") != text.count(")"):
        text = text.strip("( )")
    text = text.strip("[] ")
    out = []
    for word in re.split(r"\s*(?:,\s*&?|&)\s*", text):
        number = "".join(re.findall(r"\^(\d)\^", word))
        word = re.sub(r"\^\d\^", "", word)
        if re.match(r"-|˚", word) and (word[0] == "˚" or ending):
            word = complete(head, word)
        words = [word]
        if found := re.search(r"\(([^()]*)\)", word):                    # "sanghaṭ(ṭ)ita"; "(a)sajjamāna" is the negative
            inside = [] if found.start() == 0 else [word.replace("(", "").replace(")", "")]
            words = [word.replace(found.group(0), "").strip("-"), *inside]
        for one in words:
            joined = one.replace("-", "") if re.search(r"-(?:[^-]{1,4}|eti|itvā)$", one) and "-" in one else one
            if WORD.fullmatch(joined) and (joined, number) not in out:
                out.append((joined, number))
    return out


PREFIXES = {"a", "an", "su", "sup", "dur", "du", "dup", "dun", "dub", "duk", "dus", "ap", "sa", "ni", "nir", "sub"}
ENDINGS = {"ŋ", "e", "ena", "ā", "āya", "esu", "ehi", "ānaŋ", "āni", "nī", "inī", "yikā", "ī", "tā", "tta", "yaŋ", "to", "assa", "vant"}


def written_out(text: str, head: str) -> str:
    """"dur˚" beside anurakkhiya → duranurakkhiya, "˚ŋ karoti" beside gleaning → the accusative, "-kula" → head-kula."""
    head = head.strip("˚-*")

    def word(token: str) -> str:
        if "˚" not in token:                                             # "-kula"; "-âbhiseka"; "-kappiyâkappiya"
            fused = re.match("-[âîûôê]", token)
            return token[1:] if token[1:].startswith(head[:-1]) else head[:-1] + token[1:] if fused else head + token
        before, after = re.split(r"[-–]?˚[-–]?", token.lstrip("-"), maxsplit=1)
        if before == head[0] and not after:                              # "pahaŋsīyati+k˚"
            return head
        whole_word = head
        if after in ENDINGS:
            whole_word = complete(head, after) or head
        elif after:
            fused = after[0] in "âîûôêaāiīuū" and head[-1] in "aāiīuū" and "˚-" not in token
            whole_word = (head[:-1] if fused or after[0] in "âîûôê" else head + "-") + after
        if before:
            direct = before in PREFIXES or before[-1] not in "aāiīuūeoŋ"
            whole_word = before + ("" if direct else "-") + whole_word
        return whole_word

    return re.sub(rf"(?<![{LETTER}])[{LETTER}-]*˚[{LETTER}-]*|(?<![{LETTER}˚-])-[{LETTER}]+(?:-[{LETTER}]+)*", lambda m: word(m.group(0)), text)
