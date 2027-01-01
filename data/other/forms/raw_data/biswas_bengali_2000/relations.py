"""The words that lead from one Bengali word to another: "var. of", "same as", "fem. of", "see"."""

from __future__ import annotations

import re

MISPRINTS = [(re.compile(old), new) for old, new in (
    (r"\bspeil\.", "spell."), (r"\bcurrup\.", "corrup."), (r"\bfrom of", "form of"), (r"\bspellings or\b", "spellings of"),
    (r"\bvar\.? or\b", "var. of"), ("obsoelete", "obsolete"), (r"^ref\. spell", "rej. spell"), ("poet, corrup", "poet. corrup"),
    ("coll, corrup", "coll. corrup"), ("alt, spell", "alt. spell"))]


def table(text: str) -> dict[str, str]:
    return dict(item.strip().split(": ") for item in text.split(";"))


WORDS = table("""
    var: variant; variants: variant; variation: variant; spell: spelling; spellings: spelling; forms: form; corrup: corruption;
    corrups: corruption; corruptions: corruption; contr: contraction; abbr: abbreviation; dim: diminutive; fem: feminine; masc: masculine;
    pl: plural; compar: comparative; super: superlative; imperf: conjunctive participle; imp: imperative; poss: possessive;
    alt: alternative; rej: rejected; pop: popular; coll: colloquial; poet: poetic; dial: dialectal; obs: obsolete; arch: archaic;
    inc: incorrect; erron: erroneous; loos: loose; ori: original; for: formal; lit: literary; affec: affectionate; vul: vulgar;
    facet: facetious; collec: collective; correl: correlative; n: noun; a: adjective; pro: pronoun; joc: jocular; myth: mythology;
    theol: theology; sfx: suffix
""")
# a reference in these words alone says no more than "another form of", with labels that are tags
PLAIN = set("var variant variants variation spell spelling spellings form forms alt coll pop poet dial obs arch vul for and or poetic the".split())
TAGS = table("""
    coll: colloquial; pop: colloquial; poet: poetic; poetic: poetic; dial: dialectal; obs: archaic; obsolete: archaic; arch: archaic;
    vul: vulgar; for: formal; honorific: honorific; emphatic: emph
""")
INFLECTION_TAGS = {name: tags.split() for name, tags in table("""
    fem: f; masc: m; mas: m; pl: pl; imperf: conjunctive-participle; imp: impv; poss: poss; pr: pres; pt: pret; fut: fut;
    1st: first-person; 2nd: second-person; 3rd: third-person; n: noun; a: adj; pro: pron
""").items()}
INFLECTION_WORDS = table("""
    fem: feminine; masc: masculine; mas: masculine; pl: plural; compar: comparative; super: superlative; imperf: conjunctive participle;
    poss: possessive
""")
INFLECTED = re.compile(r"\b(?:fem|masc|pl|compar|super|imperf|imp|poss)\b|per\.|pr\. ?(?:pt|t)\b|verb-root|\bthe form of")


def mend(relation: str) -> str:
    relation = " ".join(relation.strip(" ,.").split())
    for pattern, new in MISPRINTS:
        relation = pattern.sub(new, relation)
    return relation


def kind(relation: str) -> str:
    """variant, same, infl, dim, correl, see, seealso, also, cp or opp"""
    text = relation.lower().strip(" ,.")
    if text.startswith("see also the older form"):
        return "variant"
    if text in ("see also", "also see"):
        return "seealso"
    if text == "also":
        return "also"
    for beginning in ("see", "cp", "opp"):
        if text.startswith(beginning):
            return beginning
    if "same as" in text:
        return "same"
    if "correl" in text:
        return "correl"
    if text.startswith("dim"):
        return "dim"
    return "infl" if INFLECTED.search(text) and "collec" not in text else "variant"


def in_words(relation: str) -> str:
    """``coll. corrup. of`` → colloquial corruption"""
    text = re.sub(r"\bof\b\.?$", "", relation.strip())
    text = re.sub(r"\((?:used|chiefly|usually|often)[^()]*\)", "", text).replace("&", "and").strip(" ,.")
    for old, new in ((r"\bp\. of the verb-root\b", "past"), (r"\bpr\. pt\b", "present participle"), (r"\bpr\. t\b\.?", "present"),
                     (r"\b2nd pers?\. imp\b", "second person imperative"), (r"\b(1st|2nd|3rd) per\b\.?", r"\1 person")):
        text = re.sub(old, new, text)
    text = re.sub(r"\b(?:an?|the) (?=[a-z-]{3})", "", text)                                  # the article, not "a." = adjective
    text = re.sub(r"([A-Za-z]+)\.?", lambda m: WORDS.get(m[1], m[1]), text).replace("(", "").replace(")", "")
    text = re.sub(r"^(?:an?|the|and|but) ", "", text)
    text = re.sub(r"^(?:(?:adjective|noun|pronoun|and) )+(?=feminine|masculine|plural|comparative|superlative)", "", text)
    return " ".join(text.split())


def tags(relation: str) -> list[str]:
    return list(dict.fromkeys(TAGS[word] for word in re.findall("[a-z]+", relation.lower()) if word in TAGS))


def says_more(relation: str) -> bool:
    """Whether a reference says more than that a word is another form, with labels that are tags."""
    return not all(word in PLAIN for word in re.findall("[a-z-]+", re.sub(r"\bof\b", "", relation.lower())))


def inflection_tags(label: str) -> list[str]:
    if re.search(r"pr\. ?pt", label):
        return ["participle", "pres"]
    return [tag for word in re.findall("[A-Za-z0-9]+", label) for tag in INFLECTION_TAGS.get(word, [])]


def of_the_base(classes: list[str], inflection: list[str]) -> list[str]:
    """The word class of the base word, without its gender if the form has one: the masculine of a feminine is not feminine."""
    return [tag for tag in classes if tag not in "mf"] if {"m", "f"} & set(inflection) else classes


def classes_of(inflection: list[str]) -> set[str]:
    """The word classes that can have the form: an adverb has no feminine."""
    return {"noun", "adj", "pron"} if {"m", "f"} & set(inflection) else set()


def inflection_in_words(label: str) -> str:
    """``pt. 1st per`` → first person past"""
    if found := re.search(rf"\b({'|'.join(INFLECTION_WORDS)})\b", label):
        return INFLECTION_WORDS[found[1]]
    tenses = {"pr": "present", "pt": "past", "fut": "future", "imp": "imperative"}
    persons = {"1st": "first person", "2nd": "second person", "3rd": "third person"}
    person = [persons[word] for word in re.findall("1st|2nd|3rd", label)[:1]]
    return " ".join(person + [tenses[word] for word in re.findall("[a-z]+", label) if word in tenses])
