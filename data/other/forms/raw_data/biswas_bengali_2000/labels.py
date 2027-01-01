"""The dictionary's abbreviations: word classes and register labels become tags, the rest is written out."""

from __future__ import annotations

import re


def table(text: str) -> dict[str, str]:
    return dict(item.strip().split(": ") for item in text.split(";"))


WORD_CLASS = table("""
    n: noun; a: adj; adj: adj; v: verb; adv: adv; int: interj; exclam: interj; sfx: suffix; pfx: prefix; pro: pron;
    pron: pron; prep: prep; post: postp; con: conj; conj: conj; fem: f; masc: m; mas: m; neut: n; pl: pl; sing: sg;
    imperat: impv; imper: impv; imp: impv; inf: inf; infi: inf; refl: refl; rel: relative; relat: relative; interro: interr;
    poss: poss; nom: nom; accus: acc; dat: dat; aux: auxiliary; pr: pres; pt: pret; fut: fut; imperf: conjunctive-participle
""")
REGISTER = table("""
    coll: colloquial; pop: colloquial; sl: colloquial; infor: informal; inf: informal; for: formal; formal: formal; high: formal; High: formal;
    dial: dialectal; poet: poetic; obs: archaic; arch: archaic; aban: archaic; vul: vulgar; ind: vulgar; obsc: vulgar;
    dero: pejorative; derog: pejorative; contemp: pejorative; contem: pejorative; hon: honorific; fig: figurative;
    imi: onomatopoeia; dim: diminutive
""")
# what a label means when it stands in brackets of its own; the book spells some in several ways
WRITTEN = table("""
    a: adjective; abbr: abbreviation; abbre: abbreviation; accts: accounts; accus: accusative; adv: adverb;
    affect: affectionate; agri: agriculture; alg: algebra; alt: alternative; anat: anatomy; approx: approximately;
    arch: archaic; archi: architecture; arith: arithmetic; art: article; astr: astronomy; astro: astronomy;
    astrol: astrology; aux: auxiliary; Beng: Bengali; bio: biology; bot: botany; chem: chemistry; Christ: Christianity;
    christ: Christianity; coll: colloquial; collec: collective; collect: collective; com: commerce; comm: commerce;
    comp: compound; compar: comparative; con: conjunction; conj: conjunction; contem: contemptuous; contemp: contemptuous;
    contr: contraction; correl: correlative; corrup: corruption; cp: compare; dat: dative; dero: derogatory;
    derog: derogatory; dial: dialectal; dim: diminutive; econ: economics; elec: electricity; Eng: English;
    erroe: erroneous; erron: erroneous; esp: especially; euph: euphemism; euphem: euphemism; exclam: exclamatory;
    facet: facetious; fem: feminine; fig: figurative; for: formal; formal: formal; genit: genitive; geog: geography; geol: geology;
    geom: geometry; gr: grammar; High: High Bengali; high: High Bengali; hist: history; hon: honorific; hum: humorous;
    hyg: hygiene; idiom: idiomatic; imi: imitative; imperat: imperative; imperf: imperfect; imprec: imprecatory;
    inc: incorrect; ind: indecent; inf: informal; infor: informal; int: interjection; interro: interrogative;
    iron: ironical; joc: jocular; journ: journalism; leg: legal; ling: linguistics; lit: literally; log: logic;
    loos: loosely; loss: loosely; mas: masculine; masc: masculine; math: mathematics; mech: mechanics; med: medicine;
    metaph: metaphysics; mil: military; min: mineralogy; mod: modern; Mus: Muslim; mus: music; myth: mythology; n: noun;
    naut: nautical; neg: negative; neut: neuter; nom: nominative; obs: obsolete; obsc: obscene; opp: opposite;
    ori: originally; path: pathology; pfx: prefix; phil: philosophy; philos: philosophy; phon: phonetics; phy: physics;
    phys: physics; physio: physiology; physiol: physiology; pl: plural; poet: poetic; pol: politics; pop: popular;
    poss: possessive; prep: preposition; print: printing; pro: pronoun; pros: prosody; psy: psychology; psych: psychology;
    rare: rare; rej: rejected; rhet: rhetoric; ridi: in ridicule; sacras: sarcastic; Sans: Sanskrit; Sansk: Sanskrit;
    sarcas: sarcastic; sc: science; sculp: sculpture; sfx: suffix; sing: singular; sl: slang; spell: spelling;
    stat: statistics; theo: theology; theol: theology; theos: theosophy; trans: transitive; use: usually; usu: usually;
    v: verb; var: variant; voc: vocative; vul: vulgar; zoo: zoology; zool: zoology
""")
# words that join labels in one bracket
JOINING = set("and & or but now usu chiefly often esp also rather mostly mainly very only rare rarely more sometimes formerly "
              "in little used mod Bengali Hindu use".split())
# labels that are English words too, and labels only with their full stop
NEEDS_STOP = set("for art log leg con pop sing print mod min use high a n v pro post comp int med inc pol var spell rej voc sc".split())
# abbreviations that are written out inside a meaning
IN_TEXT = {name: WRITTEN[name] for name in """
    esp usu fig cp math geom phys theol gr myth Sans astrol astr geog alg arith facet dero sarcas loos poet obs dial coll bot phil
    rhet pros anat chem mech med ori approx opp iron ridi psy bio zoo correl lit hist econ mus Mus euphem euph
""".split()} | table("""
    sfx: suffix; pfx: prefix; fem: feminine; masc: masculine; mas: masculine; pl: plural; sing: singular; neut: neuter;
    prep: preposition; int: interjection; imperat: imperative; comm: commerce; comn: commerce; vul: vulgar; vulg: vulgar;
    hum: humorous; inc: incorrect; pop: popular; aux: auxiliary; sl: slang; log: logic; pol: politics; ety: etymologically;
    affec: affectionate; orig: originally; Ind: Indian; erron: erroneous; surg: surgery; reli: religion; biol: biology;
    meteor: meteorology; eccl: ecclesiastical; phill: philosophy; geon: geometry; idio: idiomatic
""")
# whole phrases, before the single abbreviations
PHRASES = [(re.compile(pattern), text) for pattern, text in (
    (r"\blit\. (?=crit|composition)", "literary "), (r"\bcrit\.", "criticism"), (r"\bin comp\. verbs\b", "in compound verbs"),
    (r"\bpol\. parties\b", "political parties"), (r"\bori\. sense\b", "original sense"), (r"\brel\.\)", "religion)"),
    (r"\(distr\.\)", "(distributive)"), (r"\bmath\., print\. etc\.", "mathematics, printing etc."),
    (r"\(mod\. use\)", "(in modern use)"), (r"\bas a sfx\b(?!\.)", "as a suffix"), (r"\bas a pfx\b(?!\.)", "as a prefix"),
    (r"\ban imperat\. v\.", "an imperative"), (r"\b(1st|2nd|3rd)\.? per\.", r"\1 person"), (r"\(pr\. & (?=\d)", "(present, "),
    (r"\b(used) as n\.", r"\1 as a noun"), (r"\b(used) as adv\.", r"\1 as an adverb"), (r"\b(an imperative|the) v\.", r"\1 verb"),
    (r"\(super\.\)", "(superlative)"), (r"\(pos\. deg\.\)", "(positive degree)"), (r"\busu\. imp\.", "usually imperative"),
    (r"\(com\. gen\.\)", "(common gender)"), (r"\(both t\. & i\.\)", "(both transitive and intransitive)"),
    (r"\(only i\.?\)", "(only intransitive)"), (r"\(i\. & t\.\)", "(intransitive and transitive)"),
    (r"\(dim\. of\b", "(diminutive of"), (r"\(ref\. to\b", "(with reference to"), (r"\(op\. ", "(opposite "),
    (r"\(abbr\. ", "(abbreviation "), (r"\((?:pron|pronun)\.:? [^()]*\)\s*", ""), (r"\bin\.? comp\.", "in compounds"), (r"\bHigh Beng\.", "High Bengali"),
    (r"\bas opp\. to\b", "as opposed to"), (r"\be\.? ?g\.", "e.g."), (r"\bi\. ?e\.", "i.e."),
)]


def class_tags(label: str) -> list[str]:
    """``a. & n. fem`` → adj, noun, f"""
    if "pr. pt" in label:
        return ["participle"]
    return list(dict.fromkeys(WORD_CLASS[word] for word in re.findall(r"[A-Za-z]+", label) if word in WORD_CLASS))


def is_group(text: str) -> bool:
    """Whether a text holds nothing but labels: ``poet. & obs.``, ``usu. dero.``"""
    found = re.findall(r"([A-Za-z]+)(\.?)", text)
    names = [name for name, _ in found]
    if any(name in NEEDS_STOP and not stop for name, stop in found) or re.search(r"[^A-Za-z.&,\s/—–-]", text):
        return False
    return (0 < len(names) <= 8 and all(name in WRITTEN or name in JOINING for name in names)
            and any(name in WRITTEN and name not in ("usu", "esp", "use", "comp") for name in names))


def expand_group(text: str) -> str:
    text = re.sub(r"([A-Za-z]+)\.?", lambda m: WRITTEN.get(m[1], m[1]), text.strip().replace("High Beng.", "High."))
    text = re.sub(r"\s*[—–-]\s*", ", ", re.sub(r"\s*&\s*", " and ", text))
    for old, new in (("in poetic", "in poetry"), ("in literally", "in literature")):
        text = re.sub(rf"\b{old}\b", new, text)
    for old, new in (("literally and figurative", "literally and figuratively"), ("literally and rare", "literary and rare"),
                     ("literally but rare", "literary but rare")):
        text = text.replace(old, new)
    return " ".join(text.split())


def without_formal(meaning: str) -> str:
    """The meaning for a colloquial spelling: "(formal and poetic) is not" → is not"""
    return re.sub(r"\((?:(?:formal|High Bengali|poetic|and)\s*)+\) ", lambda m: "" if re.search("formal|High", m[0]) else m[0], meaning)


def group_tags(text: str) -> tuple[list[str], bool]:
    """The tags of a group of labels, and whether they say all that the labels say."""
    tags, complete = [], True
    for name in re.findall(r"[A-Za-z]+", text.replace("High Beng.", "High.")):
        if name in REGISTER:
            tags.append(REGISTER[name])
        elif name not in JOINING or name in ("rare", "rarely", "usu", "chiefly", "often", "esp", "mostly", "mainly"):
            complete = False
    return list(dict.fromkeys(tags)), complete


def expand_text(text: str) -> str:
    """Write out the abbreviations inside a meaning."""
    for pattern, new in PHRASES:
        text = pattern.sub(new, text)

    def gender(match: re.Match) -> str:                                  # "(fem. a queen)" → "(feminine: a queen)"
        if re.match(r"(?:of|and|or|but)\b", text[match.end():]):
            return match[0]
        return f"({IN_TEXT[match[1]]}: "

    text = re.sub(r"\((fem|pl|masc|mas)\.\s*:?\s+(?=[A-Za-z])", gender, text)

    def write_out(match: re.Match) -> str:
        name, before = match[1], text[:match.start()]
        outside = before.count("(") <= before.count(")")
        if name in ("meteor", "myth", "poet", "zoo", "sing") and outside:                # English words with a full stop
            return match[0]
        if name in ("fig", "iron", "lit", "hist", "mus", "hum", "log") and outside:
            if before.strip() or not text[match.end():].strip(" .;,"):
                return match[0]
        return IN_TEXT.get(name, match[0])

    text = re.sub(r"\b([A-Za-z]+)\.(?=[\s,;:)&—–-]|$)", write_out, text)
    return text.replace("in literally", "in literature").replace("Vaishnava literally", "Vaishnava literature")
