"""The dictionary's abbreviations of grammar that stand inside a meaning, written out."""
from __future__ import annotations

import re

CASES = {"nom": "nominative", "acc": "accusative", "dat": "dative", "ag": "agent", "abl": "ablative", "gen": "genitive",
         "voc": "vocative", "loc": "locative", "instr": "instrumental", "obl": "oblique"}
CASE = "|".join(CASES)
NUMBERS = {"sg": "singular", "sing": "singular", "pl": "plural", "plur": "plural"}
GENDERS = {"m": "masculine", "f": "feminine", "masc": "masculine", "fem": "feminine"}
ORDINALS = {"1": "first", "2": "second", "3": "third"}
CLASSES = {"subst": "a noun", "adj": "an adjective", "adv": "an adverb", "interj": "an interjection", "prep": "a preposition"}

# ``good; as subst. m., a good man``; ``useless; adv. in vain``; ``the beautiful; (adj. c.g.) dark``
CLASS = re.compile(r"\b(?P<lead>as (?:an? )?|in fem\. |an? )?(?P<class>subst|adj|adv|interj|prep)\.(?: (?P<both>and|or) (?P<second>adv)\.)?"
                   r"(?:,? ?(?P<gender>(?:in )?[mf]\.(?: (?:and|or) [mf]\.)?|c\.\s?g\.|an\.)(?=[\s,;)]|$))?(?P<after>,? *)(?P<next>\S*)")


def word_class(match: re.Match) -> str:
    """``as subst. f. the season``: as a feminine noun, the season."""
    lead, name, gender, following = match["lead"] or "", CLASSES[match["class"]], match["gender"] or "", match["next"]
    kinds = [GENDERS[x] for x in re.findall(r"\b([mf])\.", gender)]
    if match["class"] == "subst" and len(kinds) == 1:
        name = f"a {kinds[0]} noun"
    elif match["class"] == "subst" and (kinds or gender.startswith("c")):
        name = "a noun, masculine or feminine"
    elif gender == "an.":
        name += " (animate)"
    if match["second"]:
        name += f" {match['both']} adverb"
    lead = "" if lead in ("a ", "an ") else "as "             # an interj. used by a woman
    if not following or following[0] in ",;:)=" or following in ("governing", "used", "and", "or", "indicating"):
        return f"{lead}{name}{match['after'].rstrip()}{' ' * match['after'].endswith(' ')}{following}"
    return f"{lead}{name}, {following}"


IN_FULL: list[tuple[str, object]] = [
    (r"\.? See the prec\.(?=\))|\s*\(ib\.\)", ""),
    (r"\bas a(n?) verb\b|\bas verb (?:conj\. [123]|\((?:in)?tr\.\))", "as a verb"), (r"\bas verb trans\.", "as a transitive verb"),
    (r"\bas verb impers\.", "as an impersonal verb"), (r"\b(inseparable|Persian) prep\.", r"\1 preposition"),
    (r"\b(another|qualifying|abusive) adj\.", r"\1 adjective"),
    (CLASS.pattern, word_class),
    # cases
    (rf"\b(with|governs|governing|in|after|occasionally|sometimes)( the)? ({CASE})\.", lambda m: f"{m[1]} the {CASES[m[3]]}"),
    (r"(?<=governing the )(\w+) (?=behind\b)", r"\1, "),
    (rf"\b({CASE})\. (?=(?:of|in) obj\.)", lambda m: CASES[m[1]] + " "),
    (rf"\bobj\. ({CASE})\.", lambda m: f"object in the {CASES[m[1]]}"), (r"\bdir\. obj\.", "direct object"), (r"(?<=of )obj\.", "the object"), (r"\bobj\.", "object"), (r"(?<=\()subj\.", "subject"),
    (r"\bprices gen\.", "prices generally"), (r"\bgen\. term\.", "genitive termination"),
    (rf"\b({CASE})\.(?!\w)", lambda m: CASES[m[1]]), (r"\bVoc\.", "vocative"),
    # number and gender
    (r"\b([mf])\.\s?(sg|pl)\.", lambda m: f"{GENDERS[m[1]]} {NUMBERS[m[2]]}"),
    (r"(?<=masc\. )sing\.|(?<=gen\. )sing\.|(?<=genitive )sing\.|(?<=the )sing\.", "singular"),
    (r"\bin (?:the )?(sg|pl|plur|m|f|masc|fem)\.(?! [a-z]*(?:thing|noun|obj|proper|names))",
     lambda m: f"in the {(NUMBERS | GENDERS)[m[1]]}"),
    (r"(?:(?<=; )|(?<=^))(sg|pl|m|f|fem|masc)\.,? (?!(?:" + "|".join(CASES.values()) + r")\b)(?=[a-z'(])", lambda m: f"({(NUMBERS | GENDERS)[m[1]]}) "),
    (r"\((sg|pl|m|f|fem|masc)\. (?!(?:or|and|of|with|" + "|".join(CASES.values()) + r")\b)(?=[\w'])", lambda m: f"({(NUMBERS | GENDERS)[m[1]]}: "),
    (r"\b(sg|pl|plur|masc|fem)\.(?!\w)", lambda m: (NUMBERS | GENDERS)[m[1]]),
    (r"(?<!letter )(?<![\w.])([mf])\.(?![\w.])", lambda m: GENDERS[m[1]]),
    (r"\bc\.\s?g\.", "common gender"),
    (r"(?<![\w.])inan\.", "inanimate"), (r"(?<![\w.])an\.(?= (?:and|or|object|obj|being|noun|thing)\b|,)", "animate"),
    # verbs
    (r"\b(past )?conj\. part\.", lambda m: f"{m[1] or ''}conjunctive participle"), (r"\bLatin part\.", "Latin participle"),
    (r"\bconj\. (?=[123]\b)", "conjugation "), (r"\b([123]) p\.\s?p\.", lambda m: f"{ORDINALS[m[1]]} past participle"),
    (r"\bpart\.$", "part"), (r"\bpast cond\b\.?", "past conditional"), (r"\binf\.", "infinitive"), (r"\bpol\. impve\b\.?", "polite imperative"), (r"\bpres\. impve\b\.?", "present imperative"),
    (r"\bimpve\b\.?", "imperative"), (r"\bben\.", "benedictive"), (r"\bcaus\.", "causal"),
    (r"(?<=; )(in)?tr(?:ans)?\. (?=[a-z])", lambda m: f"({m[1] or ''}transitive) "), (r"\b(in)?tr(?:ans)?\.(?=[\s,;)]|$)", lambda m: f"{m[1] or ''}transitive"),
    # the rest
    (r"\b(abs|verbal)\.? n(?:\.|(?=oun))", lambda m: {"abs": "abstract", "verbal": "verbal"}[m[1]] + (" noun" if m[0].endswith(".") else " n")),
    (r"(?:(?<=; )|(?<=^))(fig|obsc|onomat)\. (?=[a-z'])", lambda m: {"fig": "figuratively ", "obsc": "(obscene) ", "onomat": "(onomatopoeic) "}[m[1]]),
    (r"\bfig\.", "figuratively"), (r"; especially obsc\.?$", " (especially obscene)"), (r"\bobsc\.", "obscene"), (r"\bimperat\.", "imperative"), (r"\bonomat\.", "onomatopoeic"),
    (r"\bopp\.(?= to\b)", "opposed"), (r"\bopp\.", "opposed to"), (r"\bexc\.", "except"), (r"\bobs\.", "obsolete"), (r"\bprob\.", "probably"),
    (r"(?<=of )RT\.\s?Tr\b\.?", "Stein's translation of the Rājataraṅgiṇī"),
    (r"\ba vill\.", "a village"), (r"\bvill\.", "in villages"), (r"\bcont\.", "contemptuously"), (r"\bcomm\.", "commonly"),
    (r"\bin comp\.", "in compounds"), (r"\bcomps?\.", "compound"), (r"\binter\.", "interrogative"), (r"\badvs\.", "adverbs"),
    (r"\bimpers\.", "impersonal"), (r"\bdim\.", "diminutive"), (r"\bemph\.", "emphatic"), (r"\bnum\.", "numeral"), (r"\btech\. term\b\.?", "technical term"),
    (r"\bterm\.", "termination"), (r"\bin agric\.", "in agriculture"), (r"\brefl\. pron\.", "(as a reflexive pronoun)"), (r"\bsc\.", "namely"),
    (r"\bu\.w\. (?=ref)", "used with "), (r"\bw\. (?=ref)", "with "), (r"\bused m\.\s?c\.", "used for the sake of the metre"), (r"\bin K\.(?= is\b)", "in Kāshmīrī"),
    # languages
    (r"\bP(?:e?rs)\.", "Persian"), (r"\bS(?:k[tr]|ansk)\.", "Sanskrit"), (r"\bAr\.", "Arabic"), (r"\bonly El\.(?=,)", "only in Elmslie"),
]
COMPILED = [(re.compile(pattern), value) for pattern, value in IN_FULL]


def in_full(gloss: str) -> str:
    """A meaning without abbreviated grammar: ``to eat (with the dative of the object)``."""
    for pattern, value in COMPILED:
        gloss = pattern.sub(value, gloss)
    return gloss
