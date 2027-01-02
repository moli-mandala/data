"""Make the meaning of a word from its senses: fill in what the book leaves out with ‹id.›, ‹N.›, a dash or an equals sign."""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field

from meaning import CASE, LOOSE, Reader, Reading, Sense, unfinished
from spelling import bare, solid
from words import RING, Word, cuts, plain

FIRST = re.compile(r"(to be|one (?:should|must|may|can)|(?:very|too|quite|not|so|most|well|ill|worthy|able|unable|fit|hard|easy|difficult|liable|ready|about|possible|intending|desirous|desiring|wishing|going|having|wish|desire)"
                   r"(?: (?:of being|to be|to|of))?)\b")
REAL = ("headword", "part", "ending", "also")          # the kinds of form in thick type that are words; the others are idioms and examples
LONGER = frozenset("ka aka ika i-ka kā ikā i-kā na ana ṇa aṇa ṇā ṇī n in a ī tā ta e-ya trī mat jit ādya okas bhaṭṭa".split())
ALIKE = {"adj", "adv", "m", "f", "n", "verb", "pp"}
LABEL = {"adj": "adjective", "adv": "adverb", "m": "masculine", "f": "feminine", "n": "neuter", "pp": "past participle", "verb": "verb", "indecl": "indeclinable",
         "pron": "pronoun", "num": "numeral", "ger": "gerund", "inf": "infinitive", "prep": "preposition", "conj": "conjunction", "interj": "interjection", "part": "particle",
         "prefix": "prefix", "suffix": "suffix", "participle": "participle"}
ROOT = re.compile(r"(?:\((?:or|V\.)[^)]*\),? ?)?(?:(?:of|from|with|fr\.|for|see|v\.|caus(?:ative)?|desiderative|intensive|verb) )*(?:the )?(?:root |roots )?√ ?[^;]*")
PLACE = r"\(at the (?:end|beginning) of a compound\)"
PLACES = r"(?:\((?:at the (?:end|beginning) of (?:a|an adjective) compound|plural|dual|singular|for the metre|masculine|feminine|neuter|adjective|adverb)\)(?: and)? ?)*"
SAME = re.compile(rf"^({PLACES})((?:sometimes |often |generally |probably |perhaps |metrical |irregular |\(probably incorrect(?:ly)?\) |(?:only )?(?:in weak cases |nominative (?:singular |dual )?)?)?)"
                  r"= ?(?:([1-9])\. )?(-?[^\s,;()]+(?:-[^\s,;()]+)*)(?:\s*,\s*(.*))?$")
CASE_OF = re.compile(r"^\(?= ((?:(?:ablative|locative|instrumental|genitive|dative|accusative|nominative)(?: (?:or|and|singular|dual|plural))* ?)+of (?:pronoun |prn\.? )?(?:\S*[āīūṛṅñṭḍṇśṣṃḥ]\S*|idam|eka|ta|ya|ka|para|anya|itara|apara|sarva))(?![-\w])"
                     r"(?: in all numbers and genders)?\)?[,;:.]? ?")          # ‹= lc. of idam, in this›
FROM = re.compile(r"^((?:\([^()]*\) )*)\(((?:of|from|also|strong base|weak base|metrically often|Prakrit|abbreviation for) (?:[^()]*[āīūṛṅñṭḍṇśṣṃḥáíúéóâ][^()]*|(?:relative )?(?:\d\. )?(?:a|u|na|ta|ya|tanu|sura|sama|satya|yuvan|aham)(?:, which see)?))\),? ?")
SEE = re.compile(r"^(?:v\.|see) (?:\d\. ?)?(-?[^\s,;()]+)$")       # ‹v. kad›
OF = re.compile(r"^of (-[^\s,;()]+)(?:,? (?:v\. that word|which see))?$")                # ‹-ghnī, f. of -han›
INSTEAD = re.compile(rf"^((?:{PLACE} ?)?)((?:probably |perhaps |sometimes |often )?(?:incorrect(?:ly)?|\(?various reading\)?|metrical(?:ly)?|\(for the metre\)|bad reading"
                     r"|(?:later|inaccurate|incorrectly) spelling|abbreviat(?:ion|ed)))(?: spelling)? for (-?[^\s,;()]+)$")
NESS = re.compile(r"(?<![^\s(;])-(ness|ly|bly)\b")
CASES = ("ablative", "accusative", "instrumental", "dative", "genitive", "locative", "nominative", "vocative")
DEGREE_OF = re.compile(r"(?:\([^()]*-\) ?)?(?:\(of ([^()\s]+)\),? ?|of ([^\s;:,]+)(?=$|[:;,]) ?[:;,]? ?)")
RARE = re.compile(r"\((?:very |rather |more |less )?(?:rare|common|rarely|commonly|usual)\)")
SANSKRIT = re.compile(r"[āīūṛṝḷṅñṭḍṇśṣṃḥáíúéóẹọ‿]|-$|^-")


# words that say how a word is construed or used, and not what it means
CONSTRUCTION = frozenset("""accusative dative instrumental locative genitive ablative nominative vocative inf infinitive gd gerund pt participle participles pr pres ps passive pp fp act active int tr
 imps impersonal aor pf ft impv opt base stem st adverb adjective noun nouns abstract verbal ɴ prs person persons thing things price place subject object abs cpv cs des simple vb verb verbs root form forms
 with without or and of in the a an also only often sometimes rarely generally usually exceptionally chiefly very common rare rarer less always almost invariably nearly especially predicatively partitive
 later once alone mostly neuter masculine feminine singular plural dual both this sense meaning ordinary like as well when by from for to at on iti oratio recta iva metre metrical epic epics
 compound compounds end beginning various reading P Ā Ⅰ Ⅱ Ⅲ Ⅳ Ⅴ Ⅵ Ⅶ Ⅷ Ⅸ Ⅹ astrol grammar lexicographers figuratively account other going after before used tense tenses agent means
 usual Vedic Classical Sanskrit Epic Sūtras Brāhmaṇas Rigveda Atharvaveda invariably
 no finite compare conditional is that has have not can be occurs confused CAR ŚRĀ ŚRI Ⅰ Pr pot yadi
 prati upari saha manas punar iha yatra tatra samam kim na upa ut adhi vi pari ni ud api apa tira manasi""".split())
FOREIGN = re.compile("[āīūṛṝḷṅñṭḍṇśṣṃḥáíúéóẹọ√‿*]|-$|^-")
# whole remarks on the use of a verb: ‹the past action being expressed by a pp. + yad›, ‹often confused with √ spand›
REMARK = re.compile(r"(?:^\s*|(?<=[,;:)] ))(?:many forms of this compound|the initial of this root|the past action being|(?:exceptionally of )?the remote object|compare √|always at end of a verse|only gd\."
                    r"|often with inf\. which|(?:often |pra-, )?incorrectly for |also \+ [a-z]|often confused with|(?:also |often |rarely |generally )?with (?:accusative|instrumental|dative|ablative|genitive|locative) of |= (?:hata|dagdha|bhraja)$|(?:various reading |v\. r\. )?ud \+ plu$|in pra-sabham$).*$", re.S)


def construed(piece: str, noun: bool = False) -> bool:
    if not noun and re.match(r"(?:with |2\.? |or )?(?:the )?(?:accusative|dative|instrumental|locative|genitive|ablative|nominative|inf)\b", piece.strip()):
        return True
    words = re.findall(r"[^\s.,;:()&+=]+", piece)
    return all(w in CONSTRUCTION or FOREIGN.search(w) or w.isdigit() for w in words)


def bracket(text: str, noun: bool = False) -> str:
    """The contents of a bracket without remarks on the construction: ‹clothes: accusative› is ‹clothes›, ‹vikrayeṇa, that is, sell› is ‹sell›."""
    if "—" in text:                                    # ‹a condition: … e. g. saṃparkam —, be united; …›: examples
        text = re.split("[:;]", text)[0]
    if re.match("(?:in grammar|at the end of a compound|for the metre)$", text):
        return ""
    text = REMARK.sub("", text)
    m = re.match(r"([^,;:]*), that is, (.*)$", text)
    if m and construed(m[1], noun):
        text = m[2]
    pieces = re.split(r"([,;:] ?)", text)
    kept = [(pieces[i - 1] if i else "", p) for i, p in enumerate(pieces) if i % 2 == 0 and p.strip() and not (construed(p, noun) and p.strip() != "etc.")]
    if not [p for _, p in kept if p.strip() not in ("etc.", "e.g.", "e.g", "i.e.")]:
        return ""
    return re.sub(r"\s+", " ", "".join((sign if i else "") + p for i, (sign, p) in enumerate(kept))).strip(" ,;:")


# what the reader writes in round brackets for a label; inside another bracket these stand without their own
INNER = frozenset("""at the end of a compound|at the beginning of a compound|figuratively|in grammar|in philosophy|in rhetoric|in ritual|in drama|in law|various reading
according to the commentator|collectively|for the metre|Buddhist|conjecture|lexicographers|plural|singular|dual|person|double""".replace("\n", "|").split("|")) | frozenset(CASE.values())
LABELS = re.compile("(?:(?:" + "|".join(sorted({*INNER, *"adjective adverb masculine feminine neuter verb indeclinable pronoun numeral gerund infinitive preposition conjunction interjection particle prefix suffix participle comparative superlative middle active passive".split(), "past participle"}, key=len, reverse=True)) + ")(?: and |, |; | )?)+")
GOVERNED = re.compile(r"\b(?:accusative|genitive|instrumental|dative|ablative|locative|nominative|vocative|inf\.|at the (?:end|beginning) of a compound)")
KEPT = re.compile("(?:only|used in|nominative|(?:ablative|instrumental|genitive|locative|dative) (?:singular |plural |dual )?of) ")          # a bracket that tells something of the word's forms


def unnested(text: str) -> str:
    """‹lofty (also (figuratively))› as ‹lofty (also figuratively)›."""
    out, depth, at = "", 0, 0
    while at < len(text):
        m = re.compile(r"\(([^()]*)\)").match(text, at) if depth else None
        if m and m[1] in INNER:
            label, after = m[1], text[m.end():]
            if label in ("in grammar", "in rhetoric") and re.search(r"\ba $", out) and re.match(" [a-z]", after):
                label = {"in grammar": "grammatical", "in rhetoric": "rhetorical"}[label]          # ‹of a gr. rule›
            elif label == "figuratively" and out.endswith("rhetorical "):
                label = "figure"
            elif label == "in philosophy" and re.search(r"[A-ZĀ]\S+ $", out):
                label = "philosophy"                   # ‹Vedānta ph.›
            elif label == "according to the commentator":
                label = "commentary" if after.startswith(" on ") else "the commentator" if out.endswith("according to ") else label
            elif label == "various reading" and re.match(r" (?!for\b)\S", after):
                label = "various reading:"
            elif label.startswith("at the end of") and out.endswith("(") and re.match(r",? [a-z]", after):
                label = "at the end of a compound:"    # ‹jar (—˚, a. jar-shaped)›
                after = re.sub("^,? (?:adjective |that is, )*", " ", after)
                text, m = text[:m.end()] + after, re.compile(r"\(([^()]*)\)").match(text, at)
            out, at = out + label, m.end()
            continue
        depth = depth + 1 if text[at] == "(" else max(0, depth - 1) if text[at] == ")" else depth
        out, at = out + text[at], at + 1
    return out


def apposition(text: str) -> str:
    """‹± app. ac.›, ‹w. app.›: the short form stands for ‹in apposition› and for the noun that is so used."""
    text = text.replace("in in apposition", "in apposition").replace("in apposition accusative", "accusative in apposition")
    return text.replace("(with in apposition", "(with a noun in apposition").replace("(: ", "(")


def polished(text: str, notes: list[str]) -> str:
    """A meaning without labels in double brackets and without what only says how the word is construed: ‹story (about, g. or —˚)› is
    ‹story (about)›. What tells something of its forms, ‹(only g. pl.)›, becomes a note."""
    def one(m: re.Match) -> str:
        if LABELS.fullmatch(m[1]) or not GOVERNED.search(m[1]):
            return m[0]
        left = bracket(m[1], True)
        lead = re.match(r"at the (?:end|beginning) of a compound:", m[1])
        if not left and KEPT.match(m[1]):
            notes.append(m[1])
        if left and lead and not left.startswith("at the "):
            left = f"{lead[0]} {left}"
        return f"({left})" if left else ""
    text = tidy(re.sub(r"\(([^()]*)\)", one, apposition(unnested(text))).replace("ɴ.", "noun"))
    if re.match(r"(?:\([^()]*\),? ?)*\(\?\)", text):   # ‹m. or n. (?) X›
        notes.append("gender uncertain")
    return headed(text)


CASED = "accusative|instrumental|dative|ablative|genitive|locative|nominative|vocative"
HEAD_WORD = rf"(?:{CASED}|singular|plural|dual|at the (?:end|beginning) of an? (?:adjective )?compound(?:; adverb)?)"
HEAD_LABEL = rf"\(({HEAD_WORD}(?:(?:, | or | and | ){HEAD_WORD})*)\)"
TWO_LABELS = re.compile(rf"^{HEAD_LABEL}[\s,]*(?:(or|and|&) ?)?{HEAD_LABEL}")
ONLY_LABELS = re.compile(rf"(?:{HEAD_LABEL}[\s,]*(?:(?:or|and|&)\s*)?)+")


WITH = re.compile(r"^((?:\([^()]*\) )*)with (?!neg\.|interr\.|inf\.|rel\.)((?:[^\s,;()]*[āīūṛṅñṭḍṇśṣṃḥ][^\s,;()]*|kṛ|etc\.|or|and)(?: (?:[^\s,;()]*[āīūṛṅñṭḍṇśṣṃḥ][^\s,;()]*|etc\.|or|and|agni))*)"
                  r"(?:,? (masculine|feminine|neuter)\b,?|,) (?=[a-zA-Z])")          # ‹with diś, f. south›


def headed(text: str) -> str:
    """‹(instrumental), (ablative) or (genitive) X› as ‹(instrumental, ablative or genitive) X›, and ‹(locative) (plural) X› as ‹(locative plural) X›."""
    text = text.strip(" ,")
    while m := TWO_LABELS.match(text):
        sep = {"or": " or ", "and": " and ", "&": " and "}.get(m[2] or "", "")
        if not sep:
            sep = " " if re.search(f"(?:{CASED})$", m[1]) and re.fullmatch("singular|plural|dual", m[3]) and "," not in m[0][:m.start(3)].rpartition(")")[2] else ", "
        text = (f"({m[1]})" if m[1] == m[3] else f"({m[1]}{sep}{m[3]})") + text[m.end():]
    text = re.sub(rf"^{HEAD_LABEL} ?,? ?", r"(\1) ", text).strip(" ,")
    text = re.sub(r"^((?:\([^()]*\) )*)(?:that is, |\(\?\) )", r"\1", text)          # ‹—˚ = X›, ‹m. or n. (?) X›
    return WITH.sub(lambda m: f"{m[1]}(with {m[2]}{', ' + m[3] if m[3] else ''}) ", text)


LITERAL = re.compile(rf"^\((?!(?:{CASED}|singular|plural|dual|at the|with|in|also|according|figuratively|middle|passive|active|RV|AV)\b)[^()]*\), (?=\S)")
ON_FORM = re.compile(r"\((?:\?|(?:sometimes|only|also|rarely|generally|often) (?:singular|plural|dual)|for the metre|(?:less|more) correct|corrupt|Pr\.|commoner form|in philosophy|in a-"
                    r"|only \S*[āīūṛṅñṭḍṇśṣṃḥ.-].*|only before .*|of \S+|(?:at the end of a compound: )?with object or instrument|irrespective .*|feminine of .*|accusative feminine|[^ ()]{1,10}|- ?\S{1,4})\)")


def with_bracket(senses: list[Sense], rest: str, text: str, classes: str) -> list[Sense]:
    """What stands beside ‹id.›: ‹(water-bearing), id.› is ‹(water-bearing), cloud›, ‹id. (especially of elephants)› the same with its bracket."""
    if not rest or ON_FORM.fullmatch(rest):
        return senses
    if not re.fullmatch(r"\([^()]*\)", rest) or not senses or rest.startswith(("(also ", "(various reading")):
        return [*senses, Sense(rest[1:-1] if rest.startswith("(also ") and rest.count("(") == 1 else rest, classes)]
    first = senses[0]
    first.text = f"{rest}, {first.text}" if text.lstrip().startswith("(") else f"{first.text} {rest}"
    return senses


def relabelled(text: str, labels: str) -> str:
    """The same meaning with other labels: ‹(plural) sheep and goats› and ‹sg. id.›."""
    m = re.match(HEAD_LABEL, text)
    return f"{labels} {text[m.end():].strip() if m else text}".strip()


# abbreviations of the book that stand in the text without a mark of their own
SHORT = {"pot.": "potential", "potent.": "potential", "pr.": "present", "impv.": "imperative", "neg.": "negative", "prs.": "person", "ft.": "future", "fut.": "future", "vb.": "verb",
         "inf.": "infinitive", "rel.": "relative", "pcl.": "particle", "pcls.": "particles", "prn.": "pronoun", "prns.": "pronouns", "pns.": "pronouns", "inter.": "interrogative",
         "interr.": "interrogative", "intr.": "interrogative", "ps.": "passive", "prp.": "preposition", "aor.": "aorist", "impf.": "imperfect", "cs.": "causative", "ij.": "interjection",
         "pt.": "participle", "int.": "intransitive", "num.": "numeral", "px.": "prefix", "intv.": "intensive", "refl.": "reflexive", "rfl.": "reflexive", "pf.": "perfect",
         "cpds.": "compounds", "cpd.": "compound", "spv.": "superlative", "cpv.": "comparative", "imps.": "impersonal", "cj.": "conjunction", "cjs.": "conjunctions", "enc.": "enclitic",
         "indef.": "indefinite", "correl.": "correlative", "cor.": "correlative", "gd.": "gerund", "opt.": "optative", "excl.": "exclamation", "ord.": "ordinal", "nl.": "namely",
         "ir.": "irregular", "indecl.": "indeclinable", "strg.": "strong", "wk.": "weak", "sts.": "sometimes", "Sts.": "Sometimes", "Ts.": "titles", "Pr.": "Prakrit", "Gk.": "Greek",
         "Gr.": "Greek", "Engl.": "English", "cent.": "century", "med.": "medical"}
SHORTENED = re.compile(r"(?<![\w.'-])(?<!per )(" + "|".join(re.escape(x) for x in sorted({*SHORT} - {"pot."}, key=len, reverse=True)) + r")(?=[\s,;:)]|$)")
POTENTIAL = re.compile(r"(?<=\bwith )pot\.(?=[\s,;:)])|(?<=\bor )pot\.(?=[\s,;:)])|(?<=\band )pot\.(?=[\s,;:)])|(?<=\w, or )pot$|(?<=\w, )pot\.(?=,)")          # and not the vessel
LAST = re.compile(r"(?<![\w.'-])(pcls?|prs|pf|prns?|cpds?|impv|aor|impf|intv)(?=\)?(?:;|$))")          # the full stop is gone with the end of the meaning
VOICE = re.compile(r"(?<![\w.])([PĀ])\.(?= (?:of|if|by) [a-zA-Z])")                                  # ‹P. if done by the priest, Ā. by the sacrificer himself›
FRACTIONS = {"1/2": "½", "1/4": "¼", "3/4": "¾", "1/3": "⅓", "2/3": "⅔"}
DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁄", "01234567890123456789/")


TITLES = {"RV.": "Rigveda", "AV.": "Atharvaveda", "TS.": "Taittirīya-Saṃhitā", "VS.": "Vājasaneyi-Saṃhitā", "TB.": "Taittirīya-Brāhmaṇa", "Ait. Br.": "Aitareya-Brāhmaṇa"}
CITED = re.compile("(?<![\\w.])(" + "|".join(map(re.escape, TITLES)) + ")")          # ‹the hymn RV. X, 94›


def in_full(text: str) -> str:
    """A finished meaning without the marks of the book, and its abbreviations written out."""
    text = re.sub(r"</?[a-z]+>", "", text).replace("&c.", "etc.")
    text = re.sub(r"[^\s()',;:]*‿[^\s()',;:]*", lambda m: solid(m[0]), text)
    text = re.sub(r"〈([a-zβ0-9]+)\.?〉 ?", r"(\1) ", text)
    text = re.sub(r"(^|; )\((singular|plural|dual)\) (and|or|&) ((?:neuter |masculine |feminine )?(?:singular|plural|dual))\b ?", r"\1(\2 \3 \4) ", text).replace(" & ", " and ")
    text = re.sub(r"\b(in an|of|some) a\. (?=cpd)", lambda m: f"{m[1]} adjective ", text)
    text = SHORTENED.sub(lambda m: SHORT[m[1]], POTENTIAL.sub("potential", text))
    text = VOICE.sub(lambda m: "active" if m[1] == "P" else "middle", LAST.sub(lambda m: SHORT[m[1] + "."], text))
    text = re.sub("[⁰-⁹¹²³]+⁄[₀-₉]+", lambda m: FRACTIONS.get(x := m[0].translate(DIGITS), x), text)
    text = CITED.sub(lambda m: TITLES[m[1]], text)
    text = re.sub(r"(?<=\()& (?=(?:passive|intransitive|middle|causative)\))", "also ", text)
    text = re.sub(r"(?<=\S) & (?=\S)|(?<=\()& (?=\S)", lambda m: " and " if m[0].startswith(" ") else "and ", text)
    text = re.sub(r"\b(in|to) \1\b", r"\1", text).replace("opposite of to ", "opposed to ")     # ‹stock example in gr.›, ‹wishing to› + ‹to expiate›
    text = WITH_NOUN.sub(with_noun, CASE_FIRST.sub(r"\1(\2) ", text))
    return WITH_KIND.sub(lambda m: f"{'; ' if m[1] in (': ', ', ') else m[1]}(with {re.sub('[()]', '', m[2])}) ", text)


LEFT_ALONE = re.compile(rf"(\S+), ((?:{LOOSE})(?: (?:or|…) (?:{LOOSE}))*(?:, (?:or )?(?:{LOOSE})(?: (?:or|…) (?:{LOOSE}))*)*)(?=[;,]|$)(?!, (?:or |and )?(?:{LOOSE}|like|near|without)\b)")
INDECLINABLE = frozenset("adv conj ger interj interr part prefix prep pron".split())
INFLECTED = frozenset("adj caus denom desiderative f intensive m n participle pp verb".split())


def governed(text: str, tags: list[str]) -> str:
    """A preposition that stands alone after a comma, now that the case which it goes with is gone, in a bracket: ‹hostility, enmity, towards
    (g., lc.)› is ‹hostility, enmity (towards)›. Adverbs and prepositions can mean just that: ‹above, beyond, after›."""
    if INDECLINABLE & set(tags) and not INFLECTED & set(tags):
        return text

    def one(m: re.Match) -> str:
        before = text[:m.start()]
        if before.count("(") + m[1].count("(") > before.count(")") + m[1].count(")") or re.fullmatch(rf"(?:{LOOSE}|like|near)", m[1].strip("()")):
            return m[0]                                # inside a bracket, or one of several: ‹being in, on, or at›
        return m[0] if before.endswith("that ") and m[1] == "is" else f"{m[1]} ({m[2]})"
    return LEFT_ALONE.sub(one, text)


KIND_OF_WORD = "(?:adjective|adverb|conjunction|feminine|infinitive|interjection|masculine|neuter|numeral|particle|preposition|pronoun)"
NUMBERS = "(?:singular|plural|dual)(?:(?:, | and | or )(?:singular|plural|dual))*"
SIDE_BY_SIDE = re.compile(rf"\(({KIND_OF_WORD}(?:(?:, | and | or ){KIND_OF_WORD})*)\) "
                          rf"\(((?:{NUMBERS}|at the (?:end|beginning) of|with (?:{CASED})|{CASED})\b[^()]*)\)")


def joined(text: str) -> str:
    """Two labels that stand side by side, in one bracket: ‹(masculine) (plural) the Kurus› is ‹(masculine plural) the Kurus›."""
    def one(m: re.Match) -> str:
        return f"({m[1]} {m[2].replace(', ', ' and ')})" if re.fullmatch(NUMBERS, m[2]) else f"({m[1]}, {m[2]})"
    return SIDE_BY_SIDE.sub(one, text)


CASES = r"(?:accusative|instrumental|dative|ablative|genitive|locative|nominative|vocative)(?: (?:singular|plural|dual|feminine|masculine|neuter))*"
CASE_FIRST = re.compile(                               # ‹instrumental against the will of›: the case that has this meaning goes into a bracket
    rf"(^|; |(?<!preceding)\) )((?:(?:only|generally|rarely|mostly|sometimes|often|also) )?{CASES}(?:(?:, | or | and ){CASES})*),? (?=[a-zA-Z('-])(?!music|particle|Tatpuruṣa|of\b)")
GENDER = r"(?:masculine|feminine|neuter)"
WITH_NOUN = re.compile(                                # ‹sacred to Brahman: with tīrtha, neuter part of the hand›: the noun that the adjective stands with, likewise
    rf"(: |, |; |^|(?<=\) ))with((?: or without)? [^\s,;()]+)(?:, {GENDER}\b(?: or ([^\s,;()]+), {GENDER}\b)?)(?: \(also plural\))?,? (?:that is, )?(?=\S)"
    rf"|\(with((?: or without)? [^\s,;()]+), {GENDER}(?: or ([^\s,;()]+), {GENDER})?\) ?")

KIND = rf"(?:{CASES}|(?:a |the |another )?(?:negatives?|numerals?|interrogatives?|imperative|potential|present|infinitive|past participle|participle|nouns?(?: also)?|adjectives?|verbs of going))"
WITH_KIND = re.compile(                                # ‹with ablative on account of›, ‹with negative, = never›
    rf"(^|: |; |(?<=\) ))with ({KIND}(?:(?:, or |, and |, | or | and )(?:{KIND}|\(at the (?:end|beginning) of a compound\)))*)[:,]? (?:that is, )?(?=[a-zA-Z('-])(?!of\b)")


def with_noun(m: re.Match) -> str:
    mark, noun, other = ("", m[4], m[5]) if m[4] else ("; " if m[1] in (": ", ", ") else m[1], m[2], m[3])
    return f"{mark}(with{noun}{f' or {other}' if other else ''}) "


def tidy(text: str) -> str:
    text = text.replace("ʼ", "'").replace("’", "'").replace("‘", "'").replace("¤", "").replace("\u00ad", "")
    text = re.sub(r"〈\d+\.?〉", " ", RARE.sub(" ", text))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\( ", "(", text)
    text = re.sub(r"(?<=[a-z]) \((s|es|r)\)(?![a-z])(?: (?='s\b))?", r"(\1)", text)              # ‹brother(s) and sister(s)›, ‹Jeta(r)'s forest›
    text = re.sub(r"(?<=[a-z]{3}) -(?=(?:range|kind|frost|bodied|abandoned|expected)\b)", "-", text).replace("(hoar) -frost", "(hoar) frost")
    text = re.sub(r" ([),;.:?!])", r"\1", text)
    text = re.sub(r"\(\s*[,;:.]*\s*\)", "", re.sub(r"\s*[,;:]+\)", ")", text))
    text = re.sub(r"([,;:])(?:\s*[,;:.])+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(" ,;:")
    text = re.sub(r"^\.\s*", "", text)
    return re.sub(r"(?<!etc)(?<!\b[A-Z])(?<!i\.e)(?<!e\.g)(?<!A\.D)(?<!B\.C)\.$", "", text).strip(" ,;:")


def ending(w: Word) -> bool:
    """A feminine that the book gives by its ending alone, ‹{@iṅguda,@} m., {@ī,@} f.›."""
    return bare(w.part).replace("-", "") in ("ā", "ī", "i", "ikā", "ṇī", "iṇī", "inī")


def genders(w: Word) -> str:
    """The genders with which the text of a word ends, without a meaning of their own: ‹a. sounding; n., {@ā,@} f. proclamation›."""
    found, rest = [], "".join("\0" if kind in ("lex", "ab") else text for kind, text in w.marks if kind not in ("nagari", "page", "hom"))
    if not re.search(r"(?:^|[;:.])\s*\0(?:[\s,]*(?:or|and|&)?[\s,]*\0)*[\s,]*(?:or|and|&)?\s*$", rest):
        return ""
    for kind, text in reversed(w.marks):
        if kind in ("lex", "ab"):
            if text not in ("m.", "f.", "n.", "a."):
                return ""
            found.insert(0, {"a.": "adj"}.get(text, text[0]))
        elif kind not in ("nagari", "page", "hom") and re.search("[;:.]", text):
            break
    return " ".join(found)


def without(form: str, *ends: str) -> set[str]:
    """The stems that are left of a word without each of these endings that it has."""
    return {form[:m.start()] for m in (re.search(f"(?:{e})$", form) for e in ends) if m}


PARTICLE = frozenset("of to in for with from up off away about after together on into through around round upon out down like over back aside at as against by towards among near under without".split())
DETERMINER = frozenset("a an the one's his her its their what any that".split())


def beginning(phrase: str, rest: str) -> str:
    """The part of ‹tip of the nose› that a dash repeats in ‹— beak›: ‹tip of the›; of ‹knowledge of the law› before ‹of what is right›: ‹knowledge›."""
    words = re.sub(r"\([^()]*\)", " ", phrase).split()
    then = re.sub(r"\([^()]*\)", " ", rest).split()
    if not words or not then:
        return ""
    first = then[0].strip(".,;:()")
    if first in PARTICLE:
        cut = next((i for i, w in enumerate(words) if i and w == first), None) or next((i for i, w in enumerate(words) if i and w in PARTICLE), len(words))
        return " ".join(words[:cut])
    if len(words) == 1:                                # ‹cocoa-nut, — tree›, ‹god-begotten, — born›
        return words[0] if "-" not in words[0] or words[0] == "cocoa-nut" else words[0].rpartition("-")[0] + "-"
    at = max((i for i, w in enumerate(words[:-1]) if w in PARTICLE or w in DETERMINER), default=None)
    if at is None:
        return " ".join(words[:-1])
    if first in DETERMINER and words[at] in DETERMINER:
        at -= 1
    return " ".join(words[:at + 1])


def dashes(text: str, before: str) -> str:
    """‹to be given up; — concealed›: a dash repeats the beginning of the phrase before it, ‹lying —, sitting on the lap› the end of the next one. Elsewhere it leaves a gap."""
    def one(m: re.Match) -> str:
        last = text[:m.start()].rpartition(";")[2].strip(" ,") or re.split("; |, ", before.strip())[-1]
        first = FIRST.match(before.strip()) or FIRST.match(text[:m.start()].rpartition(";")[2].strip(" ,"))
        head = first[1] if first else beginning(re.split(", ", last)[-1], text[m.end():].split(",")[0]) or "…"
        return m[1] + head + ("" if head.endswith("-") else " ")            # ‹…› where nothing can be repeated
    text = re.sub(r"(\b[A-Z][a-z]+\.?|\b\d+) ?— ?(?=[A-Z][a-z]+\.?[),;]|\d)", r"\1–", text)
    while (new := re.sub(r"(^|, )— (?=[a-zA-Z])", one, text, count=1)) != text:
        text = new
    text = re.sub(r"(?:^|(?<=[;,] ))([a-z-]+) —, ([a-z-]+) ([^,;]+)", lambda m: f"{m[1]} {m[3]}, {m[2]} {m[3]}", text)
    return re.sub(r"\s*—\s*", " … ", text).strip()


def suffixed(adjective: str, suffix: str) -> str:
    """invisible and -ness, continual and -ly, irresistible and -bly."""
    if suffix == "ness":
        return re.sub("(?<=[^aeiou])y$", "i", adjective) + "ness"
    if re.search("[^aeiou]le$", adjective):
        return adjective[:-1] + "y"
    return re.sub("(?<=[^aeiou])y$", "i", re.sub("ic$", "ical", adjective)) + "ly"


def concrete(word: Word) -> str:
    """What an abstract noun in -tva or -tā belongs to: anuddhata to anuddhata-tva, but upakārin to upakār-i-tva and paramātman to
    parama‿ātma-tva, where the book prints only the ending after another word of the article."""
    base, whole = word.base.rstrip(RING), re.sub("t(?:va|ā)$", "", bare(solid(word.form)))
    if bare(solid(base)) in (whole, whole + "n") or whole == bare(solid(word.form)):
        return base
    return whole + "n" if re.search("(?:[^aāiīuū]i|[āa]tma|karma)$", whole) else whole


def adjectives(senses: list[Sense]) -> list[str]:
    """The first words of meanings that are one English word: ‹motionless›, ‹unsteady-minded›."""
    first = [s for s in senses if {"adj", "pp", "participle"} & set(s.classes.split())] or senses
    parts = [re.sub(r"\([^()]*\)", " ", part).strip(" :.") for s in first for part in re.split("[;,]", s.text)]
    return [part for part in parts if re.fullmatch("[a-z]+(?:-[a-z]+)?", part)]


def name(classes: str) -> str:
    kinds = classes.split()
    return "name of a woman" if "f" in kinds else "name" if "n" in kinds else "name of a man"


def signs(text: str) -> str:
    """± and + in words, and = between two English phrases, where the book gives the literal meaning first."""
    text = re.sub(r"± ?", "with or without ", text)
    text = re.sub(r"\((?:\+|w\.) ?(?=[^\d\s])", "(with ", text)
    text = re.sub(r"\b(also|probably) = (?=[A-ZŚṢṚĪĀŪ][a-zāī])", r"\1 ", text)
    text = re.sub(r"^((?:\([^()]*\) )*)also = (?=[a-z]{3,} ?\(?[a-z])(?!\S*[āīūṛṅñṭḍṇśṣṃḥ])", r"\1", text)      # ‹also = glittering, brilliant›
    text = re.sub(r"(?<=[a-zāīūṛ])(?<!Sanskrit) = (?=[A-ZŚṢṚĪĀŪ][^\s;,:)]+(?:$|[;,:)]| (?:or|and|\())(?!\. ))", ", that is, ", text)      # ‹N. of a river = Narmadā›
    text = re.sub(r"^= (?=(?:[A-Z][a-zāī]+|[a-z]{3,}) [a-z]{2,})(?!\S*[āīūṛṅñṭḍṇśṣṃḥ]\S* (?:of|or)\b)(?!(?:ablative|locative|nominative|accusative|genitive|dative|instrumental|short|infinitive)\b)", "", text)
    return re.sub(r" = (?=[a-z'][a-z' ]{2,})(?!\S*[āīūṛṅñṭḍṇśṣṃḥ])", ", that is, ", text)


def spellings(form: str) -> list[str]:
    """A word that the book gives with a long and a short vowel, ‹vana-rājī̆›, in both spellings."""
    short = re.sub("([āīū])̆", lambda m: {"ā": "a", "ī": "i", "ū": "u"}[m[1]], form)
    return [form] if short == form else [form.replace("̆", ""), short]


@dataclass
class Meaning:
    senses: list[Sense] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    roots: list[str] = field(default_factory=list)     # ‹√ kṛ› after a participle


class Meanings:
    """The meanings of all words of the book. Those that the book gives by pointing to another word are looked up there."""

    def __init__(self, words: list[Word], by_hand: dict[tuple[str, str], str] | None = None, returns: list[dict[str, str]] = (), gaps: list[dict[str, str]] = ()):
        self.order, self.by_hand, self.used = words, by_hand or {}, set()
        self.gaps: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
        for r in gaps:
            self.gaps[r["Article"], r["Form"]].append((r["Find"], r["Replace"]))
        self.filled: set[tuple[str, str, str]] = set()
        self.at = {id(w): i for i, w in enumerate(words)}
        self.readings: dict[int, Reading] = {id(w): Reader(w).read() for w in words}
        self.by_article: dict[str, list[Word]] = collections.defaultdict(list)
        self.by_form: dict[str, list[Word]] = collections.defaultdict(list)
        self.done: dict[int, Meaning] = {}
        self.shared: dict[int, Word] = {}              # words that share the meaning of the word after them
        self.nouns: dict[int, Word] = {}               # adverbs after which the article goes back to their noun
        for w in words:
            self.by_article[w.article.number].append(w)
            if self.real(w):
                for form in spellings(w.form):
                    self.by_form[plain(form)].append(w)
        self.give_back({(r["Article"], r["Idiom"]): r for r in returns})

    def give_back(self, returns: dict[tuple[str, str], dict[str, str]]) -> None:
        """Meanings that stand after an inflected form or an idiom and belong to the word itself.

        ‹fault: in. {@doṣeṇa,@} by mistake› is a meaning of the noun, in the instrumental. After an idiom the book often goes back to the
        word, ‹{@mūlaṃ kṛ,@} take root; n. origin›; returns.csv tells how many meanings the idiom keeps."""
        for article in self.by_article.values():
            last, lead, seen = None, "", collections.Counter()
            for w in article:
                r = self.reading(w)
                seen[w.form] += 1
                row = returns.pop((w.article.number, w.form + (f"#{seen[w.form]}" if seen[w.form] > 1 else "")), None)
                before, lead = lead, ""
                if r.senses:                           # the labels that stand before the next form
                    text = headed(r.senses[-1].text)
                    if ONLY_LABELS.fullmatch(text) or re.fullmatch(rf"{HEAD_LABEL} (?:or|and|&)", text):
                        lead = re.sub(" &$", " and", text)
                        r.senses.pop()
                if self.real(w):
                    last = self.back_to_noun(w, article) or w
                    self.finish(r)
                    continue
                if last is None or {"denom", "verb"} & set(self.reading(last).tags):
                    continue
                back, keep = None, 0
                if row is not None:
                    back, keep = r.senses[int(row["Keep"]):], int(row["Keep"])
                    assert back or lead, f"nothing returns from {w.form} in {w.article.number}: {[(x.form, [s.text for s in self.reading(x).senses]) for x in article][:14]}"
                elif before and w.kind in ("whole", "with", "ending") and " " not in w.form:
                    back = r.senses
                if back is None:
                    continue
                target = last
                name = row["Word"] if row else last.base if last.part in ("m", "ṃ") else ""
                if name:
                    target = next((x for x in article if self.real(x) and plain(x.form) == plain(name)), None if row else last)
                    assert target is not None, f"returns.csv: {name} is not in {w.article.number}"
                to = self.reading(target)
                del r.senses[keep:]
                if not keep and before:
                    if not back or len(back) == 1 and back[0].text in ("or", "and", "&"):          # ‹in. {@svadhā,@} or {@svadhayā,@} X›
                        lead = f"{before} {back[0].text if back else 'or'} {lead}".strip() if lead else before
                        continue
                    if to.senses:
                        back[0] = Sense(headed(f"{before} {back[0].text}"), back[0].classes, back[0].found, back[0].star)
                for s in back:
                    s.classes = s.classes or (row and row["Class"]) or (to.senses[-1].classes if to.senses else "")
                    to.tags += [t for t in s.classes.split() if t not in to.tags]
                    to.senses.append(s)
                self.finish(to)
        assert not returns, f"returns.csv names idioms that are not there: {[*returns][:5]}"

    def back_to_noun(self, w: Word, article: list[Word]) -> Word | None:
        """‹{@apara,@} a. hinder: {@-m,@} ad. after; m. elephant's hind foot›: a noun after an adverb in -m or -tas is the word before it. So is a
        masculine or neuter after a feminine, ‹{@iṅguda,@} m., {@ī,@} f. kind of tree; n. its nut›."""
        r = self.reading(w)
        adverb, feminine = w.part in ("m", "ṃ", "tas", "taḥ"), ending(w) and "f" in r.tags
        if not (adverb or feminine) or not r.senses:
            return None
        here = next(i for i, x in enumerate(article) if x is w)
        if adverb:
            at = next((i for i, s in enumerate(r.senses) if {"m", "f", "n", "adj"} & set(s.classes.split()) and (i or "adv" in r.tags)), None)
        else:
            at = next((i for i, s in enumerate(r.senses) if i and s.classes and "f" not in s.classes.split() and {"m", "n", "adj"} & set(s.classes.split())), None)
        before = [x for x in article[:here] if self.real(x)]
        noun = next((x for x in reversed(before) if plain(x.form) == plain(w.base)), None)
        if feminine and noun is None:                  # iṅguda and iṅgudī, peṭaka and peṭikā, sākṣin and sākṣiṇī
            stems = without(plain(w.form), "ikā", "[ai][nṇ]ī", "[āīi]")
            noun = next((x for x in reversed(before) if not ending(x) and stems & without(plain(x.form), "aka", "[ai][nṇ]", "a")), None)
        owner = before[-1] if before else None
        if owner is not None and owner.part in ("m", "ṃ", "tas", "taḥ"):
            owner = next((x for x in reversed(before) if plain(x.form) == plain(owner.base)), owner)
        if feminine and noun is not None and self.nouns.get(id(owner), owner) is noun and self.reading(noun).senses and (labels := genders(article[here - 1])):
            to = self.reading(noun)                    # ‹{@codana,@} a. urging; n., {@ā,@} f. incitement›: a meaning of the neuter too
            known = [(x.text.strip(" .,;:"), set(x.classes.split())) for x in to.senses]
            to.senses += [Sense(s.text, labels, s.found, s.star) for s in r.senses[:at] if not any(s.text.strip(" .,;:") == text and (not of or of & set(labels.split())) for text, of in known)]
            to.tags += [t for t in labels.split() if t not in to.tags]
            self.finish(to)
        if at is None or noun is None:
            return None
        self.nouns[id(w)] = noun
        to, moved = self.reading(noun), r.senses[at:]
        if feminine and not to.senses:                 # ‹{@iṅguda,@} m., {@ī,@} f. kind of tree›: both have this meaning
            to.senses = [Sense(s.text, " ".join(t for t in to.tags if t in ("m", "f", "n", "adj")), s.found, s.star) for s in r.senses[:at]]
        del r.senses[at:]
        here = {t for s in r.senses for t in s.classes.split()}
        r.tags = [t for t in r.tags if t in here or t not in {t for s in moved for t in s.classes.split()}]
        for s in moved:
            to.tags += [t for t in s.classes.split() if t not in to.tags]
            to.senses.append(s)
        self.finish(to)
        return noun

    @staticmethod
    def finish(reading: Reading) -> None:
        for s in [s for s in reading.senses if ON_FORM.fullmatch(s.text.strip(" ,;:"))]:       # ‹peṭa, m. (?), ā, f. basket›
            reading.senses.remove(s)
            if (said := s.text.strip(" ,;:()")) in ("?", "corrupt", "for the metre", "less correct", "sometimes plural"):
                reading.forms.append("gender uncertain" if said == "?" else said)
        if reading.senses and not ("adv" in reading.senses[-1].classes and re.fullmatch("(?:often|only|generally|rarely)[ .:]*", reading.senses[-1].text)):
            reading.senses[-1].text = unfinished(reading.senses[-1].text)
            if not reading.senses[-1].text:
                reading.senses.pop()

    def real(self, word: Word) -> bool:
        """Whether the form in thick type is a word of the dictionary, and not an idiom or an example. ‹-ṃ {@kṛ,@}› is an idiom."""
        if word.kind not in REAL or self.by_hand.get((word.article.number, word.form)) == "-":
            return False
        if word.part in ("m", "ṃ") and id(word) in self.at:
            following = self.order[self.at[id(word)] + 1:][:1]
            if not "".join(text for _, text in word.marks).strip(" ,;:.") and following and following[0].kind in ("whole", "with", "phrase") and following[0].article is word.article:
                return False
        return True

    def reading(self, word: Word) -> Reading:
        return self.readings[id(word)]

    def classes(self, word: Word) -> str:
        r = self.reading(word)
        return r.senses[0].classes if r.senses else " ".join(r.tags)

    def same_as(self, word: Word, target: str, seen: tuple, number: str | None = None) -> Meaning | None:
        """The meaning of the word behind ‹= X› or ‹= 2. X›."""
        target = target.strip(".,;:()")
        forms = [target]
        if target.startswith("-"):                     # ‹= -vid›: in the same article, or with the beginning of this word or of the article before
            bases = [word.base, *dict.fromkeys(w.base for w in self.by_article[word.article.number]), *cuts(word.form)[::-1]]
            place = self.at[id(self.by_article[word.article.number][0])]
            bases += [w.base for w in self.order[max(0, place - 1):place]] + cuts(self.order[max(0, place - 1)].form)[::-1]
            forms = [b.rstrip(RING) + target for b in dict.fromkeys(bases) if b]
        for form in forms:
            found = [w for w in self.by_form.get(plain(form), ()) if w is not word and id(w) not in seen]
            exact = [w for w in found if solid(w.form) == solid(form)]
            for w in [w for w in found if number and w.article.homonym == number] or exact or found:
                got = self.of(w, (*seen, id(word)))
                if got.senses:
                    return got
        return None

    def of(self, word: Word, seen: tuple = ()) -> Meaning:
        if id(word) in self.done:
            return self.done[id(word)]
        if id(word) in seen:
            return Meaning()
        r, out = self.reading(word), Meaning()
        told = self.by_hand.get((word.article.number, word.form), "")
        if told.startswith("="):                       # meanings.csv: ‹=ulbaṇa›
            got = self.same_as(word, told[1:], seen)
            out = Meaning([Sense(s.text, self.classes(word) or s.classes) for s in got.senses] if got else [], [f"= {told[1:]}"])
        elif told and told != "∅":                     # ∅: no meaning
            out = Meaning([Sense(told, self.classes(word))])
        article = self.by_article[word.article.number]
        at = next(i for i, w in enumerate(article) if w is word)
        if told:
            out.roots = [t for s in r.senses if ROOT.fullmatch(t := tidy(signs(s.text)))]
            following = next((w for w in article[at + 1:] if self.real(w) and w.aside == word.aside), None)
            if not r.tags and not r.senses and following is not None and following.sign in (",", "\0"):          # its word class, ‹-nātha or -pati, m. lord —›
                self.shared[id(word)] = following
            self.done[id(word)] = out
            return out
        if r.abstract and not r.senses:
            out.notes.append(f"abstract noun of {concrete(word)}")
        if not r.senses and not r.abstract and not r.degree and (not r.derivation or article[at + 1:at + 2] and article[at + 1].sign in ",\0"):
            following = next((w for w in article[at + 1:] if self.real(w) and w.aside == word.aside), None)
            if following is not None and (following.sign in (",", "\0", RING, "start", ")")
                                          or following.sign == ":" and following.part in LONGER and not {"pp", "adv"} & set(r.tags)):
                # ‹-tā, f., -tva, n. greatness›, ‹-rāj -rāja, m. king›, ‹bīja-pūra: -ka, m. citron›
                self.shared[id(word)] = following
                got = self.of(following, (*seen, id(word)))
                out = Meaning([Sense(s.text, self.classes(word) or s.classes) for s in got.senses], list(got.notes), list(got.roots))
                if self.reading(following).abstract and not got.senses:
                    out.notes = [f"abstract noun of {concrete(word)}"]
                self.done[id(word)] = out
                return out
        if not r.senses and not r.abstract and word.kind != "headword" and (word.part in ("m", "ṃ") or {"adv"} == set(r.tags)):
            # ‹-m, ad.› without a meaning: that of the adjective
            base = next((w for w in reversed(article[:at]) if self.real(w) and w.form == word.base), None)
            if base is not None and "adv" in r.tags:
                out.senses = [Sense(s.text, "adv") for s in self.of(base, (*seen, id(word))).senses if not s.classes or "adj" in s.classes or "pp" in s.classes]
                out.notes.append(f"adverb of {word.base}")
        if not r.senses and not out.senses and not r.abstract and not r.degree and "f" in r.tags and word.kind != "headword" and re.search("[āīūi]$", bare(word.form)):
            # ‹fisherman; {@ī,@} f.›
            base = next((w for w in reversed(article[:at]) if self.real(w) and self.reading(w).senses and "f" not in self.reading(w).tags[:1]
                         and solid(bare(word.form))[:-1].startswith(solid(bare(w.form))[:-1])), None)
            if base is not None:
                got = [s for s in self.of(base, (*seen, id(word))).senses if not s.text.startswith("name of ")]
                people = [s for s in got if "m" in s.classes.split()] or got
                out.senses = [Sense(s.text if "n" in s.classes.split() else f"(feminine) {s.text}", "f") for s in people]
                out.notes.append(f"feminine of {base.form}")
        if r.degree:
            target = next((m[1] or m[2] for s in r.senses if (m := DEGREE_OF.match(s.text))), "")
            if not target and not r.senses:            # ‹kṣép-iṣṭha, spv.; -īyas, cpv. of kṣiprá›
                target = next((m[1] or m[2] for w in article[at + 1:at + 3] if self.reading(w).degree for s in self.reading(w).senses if (m := DEGREE_OF.match(s.text))), "") or word.base.rstrip(RING)
            if target:
                out.notes.append(f"{r.degree} of {target}")
                if not [s for s in r.senses if not DEGREE_OF.fullmatch(s.text.rstrip(" .:;,"))]:
                    got = self.same_as(word, target, seen)
                    positive = got.senses if got else []
                    positive = [s for s in positive if "adj" in s.classes.split()] or positive
                    out.senses = [Sense(f"({r.degree}) {s.text}", s.classes) for s in positive]
        before = ""
        for s in r.senses:
            if r.degree and DEGREE_OF.match(s.text):
                s = Sense(DEGREE_OF.sub("", s.text), s.classes)
            for text in self.sense(word, s, before, article, at, seen, out):
                text = Sense(polished(text.text, out.notes), text.classes, text.found, text.star)
                if re.fullmatch(r"\(?(?:various reading|conjecture|lexicographers)\)?", text.text):          # ‹N. of a prince; v. r.›
                    out.notes.append(text.text.strip("()"))
                elif text.text and not ONLY_LABELS.fullmatch(text.text):
                    out.senses.append(text)
                    before = text.text
        out.notes = list(dict.fromkeys(out.notes))
        for find, replace in self.gaps.get((word.article.number, word.form), ()):              # gaps.csv: what a dash stands for, ‹reaching to the …›
            where = next((s for s in out.senses if find in s.text), None)
            if where is not None:
                where.text = where.text.replace(find, replace, 1)
                self.filled.add((word.article.number, word.form, find))
        out.senses = [s for s in out.senses if s.text]
        self.done[id(word)] = out
        return out

    def sense(self, word: Word, s: Sense, before: str, article: list[Word], at: int, seen: tuple, out: Meaning) -> list[Sense]:
        text = s.text
        if "\1" in text:                               # ‹id.›
            rest = headed(tidy(signs(text.replace("\1", " "))))
            labels = rest if ONLY_LABELS.fullmatch(rest) else ""
            if out.senses:                             # ‹drāv-aṇa, a. putting to flight; n. id.›: the sense before it
                last = out.senses[-1]
                here = re.match(HEAD_LABEL, last.text)
                if labels and here and last.classes == s.classes:          # ‹ab. certainly; in. id.›
                    out.senses[-1] = Sense(relabelled(last.text, f"({here[1]} or {labels[1:-1]})"), last.classes, last.found, last.star)
                    return []
                return with_bracket([Sense(relabelled(last.text, labels) if labels else last.text, s.classes)], "" if labels else rest, text, s.classes)
            previous = next((w for w in reversed(article[:at]) if self.real(w) and not w.aside and id(w) not in seen and (self.reading(w).senses or id(w) in self.shared)), None)
            want = (set(s.classes.split()) or set(self.reading(word).tags)) & ALIKE
            if previous is None:                       # ‹gṛdh-yin, a. greedy. gṛ́dh-ra, a. id.›: the word before, if possible one of the same class
                place = self.at[id(article[0])]
                before_it = [w for w in reversed(self.order[max(0, place - 40):place]) if self.real(w) and not w.aside and (self.reading(w).senses or id(w) in self.shared)]
                near = [w for w in before_it if w.article is before_it[0].article and (want | ({"pp"} if "adj" in want else set())) & set(self.classes(w).split() or self.reading(w).tags)]
                previous = next(iter(near or before_it), None)
            if want & {"m", "f", "n", "adj"} and id(previous) in self.nouns:                    # ‹-hela, a.: -m, ad.; m. N.: -ka, m. id.›
                previous = self.nouns[id(previous)]
            whole = self.of(previous, (*seen, id(word))) if previous else Meaning()
            got = whole.senses
            if not got:
                out.roots += whole.roots
            if "adj" in want and got and not any("adj" in g.classes.split() for g in got) and re.search("-(?:tā|tva)$", bare(previous.form)):
                # ‹a-pra-māda, a. attentive; -māda-tva, n. -ness; -mādin, a. id.›
                other = next((w for w in reversed(article[:at]) if self.real(w) and not w.aside and "adj" in self.classes(w)), None)
                got = self.of(other, (*seen, id(word))).senses if other else got
            use = [g for g in got if set(g.classes.split()) & want]
            if not use and want and want <= {"m", "f", "n"}:           # ‹vaidyut-á, a. flashing; n. fire of lightning: -kṛśānu, m. id.›
                nouns = [g for g in got if {"m", "f", "n"} & set(g.classes.split())]
                use = [g for g in nouns if set(g.classes.split()) & set(nouns[-1].classes.split())]
            use = use or got
            use = [Sense(LITERAL.sub("", g.text), s.classes) for g in use]                     # ‹(lord of day), sun› is ‹sun› for the next word
            if labels and use:                         # ‹ajāvi, m. pl. sheep and goats; aja‿avi-ká, n. sg. id.›
                use[0] = Sense(relabelled(use[0].text, labels), s.classes)
            return with_bracket(use, "" if labels else rest, text, s.classes)
        text = text.replace("\2", f" {name(s.classes or self.classes(word))} ")
        text = tidy(text)
        if ROOT.fullmatch(text):                       # ‹pp. √ krī›
            out.roots.append(text)
            return []
        m = NESS.search(text)
        if m:                                          # ‹complete: lc. -ly›, ‹a-nidra-tā, f. -ness›
            told = adjectives([Sense(text[:m.start()], "")])[-1:] or adjectives(out.senses)[:1]
            for w in (w for w in reversed(article[:at]) if self.real(w)) if not told else ():
                told = adjectives([g for g in self.of(w, (*seen, id(word))).senses if "-ness" not in g.text and not g.text.endswith("ness")])[:1]
                if told:
                    break
            if told:
                text = text[:m.start()] + suffixed(told[0], m[1]) + text[m.end():]
        m = SEE.match(text) or OF.match(text)
        if m:                                          # ‹v. kad›, ‹-ghnī, f. of -han›
            of = text.startswith("of ")
            out.notes.append(f"feminine of {m[1]}" if of else f"see {m[1]}")
            got = self.same_as(word, m[1], seen)
            return [Sense(f"(feminine) {g.text}" if of else g.text, s.classes or g.classes) for g in got.senses] if got else []
        m = INSTEAD.match(text)
        if m:                                          # ‹incorr. for maśaka›
            out.notes.append(f"{m[2].strip('()')} for {m[3]}")
            got = self.same_as(word, m[3], seen)
            return [Sense(g.text, s.classes or g.classes) for g in got.senses] if got else []
        m = CASE_OF.match(text)
        if m:
            out.notes.append(f"{m[1].strip()}".replace("prn. ", "pronoun "))
            text = text[m.end():]
            if not text:                               # ‹= lc. of ta; there; thither›
                return []
        m = FROM.match(text)
        if m and text[m.end():]:                       # ‹(of tanu) slender maiden›, ‹(also saúm-), relating to Soma›
            out.notes.append(m[2].removesuffix(", which see"))
            text = m[1] + text[m.end():]
        m = SAME.match(text)
        if m:
            place, how, number, target, rest = m.groups()
            out.notes.append(f"{how}= {target}")
            if rest and not SANSKRIT.search(target) and target not in CASES and not self.same_as(word, target, seen, number):
                out.notes.pop()                        # ‹—˚ = half-starved, famished›
                text = f"{place}{target}, {rest}"
            elif rest:
                text = f"{place}{rest}"
            else:
                got = self.same_as(word, target, seen, number)
                if got:
                    return [Sense(f"{place if i == 0 else ''}{g.text}", s.classes) for i, g in enumerate(got.senses)]
                if SANSKRIT.search(target) and target == target.lower() or target in CASES:
                    return []
                out.notes.pop()                        # ‹= adjacent›, ‹= Garuḍa›
                text = f"{place}{target}"
        return [Sense(tidy(signs(dashes(text, before))), s.classes)]


def written_out(senses: list[Sense], named: bool = False) -> str:
    """The senses in one line, each word class of a word with more than one named before its first sense."""
    kinds = []
    for s in senses:
        names = [c for c in dict.fromkeys(s.classes.split()) if c in LABEL]
        kinds.append(" and ".join(LABEL[c] for c in names if c != "verb" or len(names) == 1))
    out, last = [], None
    for s, kind in zip(senses, kinds):
        text = s.text
        if (named or len(set(kinds)) > 1) and kind != last and kind:
            text = f"({kind}) {text}"
        last = kind
        if text not in out:
            out.append(text)
    text = re.sub(" +(?=[;,])", "", in_full("; ".join(out)))
    return re.sub(r"; '(?= )", "';", re.sub(r"; '(?=$|[;,)])", "'", text))      # ‹containing the word ‘guest;’›
