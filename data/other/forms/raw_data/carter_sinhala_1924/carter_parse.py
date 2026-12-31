"""Read one article of Carter's Sinhalese–English dictionary into structured fields.

The input is DSAL's markup of one article: a headword and a body in which ``<i>`` marks the
italic labels and ``<sl>`` marks words in Sinhala script. Nothing is looked up here; links
between articles are only recorded (``Article.links``) and are resolved by ``import_carter.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from carter_text import joined
from sinhala import JOINT, clean, loose, romanise

# ------------------------------------------------------------------ labels

SUBJECTS = {
    "alg": "algebra", "anat": "anatomy", "arch": "architecture", "arith": "arithmetic",
    "ast": "astronomy", "astro": "astrology", "astrol": "astrology", "astron": "astronomy",
    "biol": "biology", "chem": "chemistry", "conch": "conchology", "eng": "engineering",
    "geo": "geography", "geog": "geography", "geol": "geology", "geom": "geometry",
    "gram": "grammar", "gam": "grammar", "leg": "law", "log": "logic", "logic": "logic",
    "math": "mathematics", "med": "medicine", "mil": "military", "mus": "music",
    "myth": "mythology", "paint": "painting", "phil": "philosophy", "phren": "phrenology",
    "print": "printing", "rhet": "rhetoric", "sculp": "sculpture", "sur": "surgery",
    "zo": "zoology", "zool": "zoology", "bot": "botany", "meta": "metaphysics",
    "opt": "optics", "min": "mineralogy", "naut": "nautical", "theol": "theology",
    "arch.": "architecture", "mech": "mechanics", "phys": "physics", "pros": "prosody",
}
SIMPLE = {
    "n": ["noun"], "a": ["adj"], "d": ["adj"], "adj": ["adj"], "ad": ["adv"], "adv": ["adv"],
    "pron": ["pron"], "pro": ["pron"], "int": ["interj"], "excl": ["interj"], "exct": ["interj"],
    "conj": ["conj"], "post": ["postp"], "part": ["part"], "prefix": ["prefix"], "suf": ["suffix"],
    "suffix": ["suffix"], "aff": ["affix"], "affix": ["affix"], "ph": ["multiword-expression"],
    "pl": ["pl"], "p1": ["pl"], "pls": ["pl"], "sg": ["sg"], "fem": ["f"], "fam": ["f"], "mas": ["m"],
    "masc": ["m"], "neu": ["n"], "neut": ["n"], "acc": ["acc"], "dat": ["dat"], "gen": ["gen"],
    "voc": ["voc"], "nom": ["nom"], "loc": ["loc"], "abl": ["abl"], "pret": ["pret"],
    "pre": ["pret"], "prat": ["pret"], "pres": ["pres"], "imp": ["impv"], "inter": ["interr"],
    "hon": ["honorific"], "res": ["honorific"], "col": ["colloquial"], "poe": ["poetic"],
    "obs": ["archaic"], "vul": ["vulgar"], "aux": ["auxiliary"], "neg": ["neg"],
    "priv": ["neg"], "emp": ["emph"], "indef": ["indef"], "indet": ["indef"],
    "num": ["num"], "coll": ["collective"], "ref": ["refl"], "refl": ["refl"], "exp": ["part"], "comp": [],
    "u": ["noun"], "x": ["verb"], "third": [], "second": [], "first": [], "temp": [],
    "v": ["verb"], "c": [], "ap": ["proper-noun"], "ep": [], "rel": [], "case": [], "very": [], "act": [],
    "signifying": [], "implying": [], "ind": [], "with": [], "fr": [], "p": [],
}
ORIGINS = {
    "port": "Portuguese", "d": "Dutch", "eng": "English", "t": "Tamil", "p": "Pali",
    "sans": "Sanskrit", "e": "Elu", "s": "Sinhalese", "h": "Hindi",
}
WORD_CLASSES = {"noun", "adj", "adv", "pron", "interj", "conj", "postp", "part", "prefix",
                "suffix", "affix", "multiword-expression", "verb", "num", "participle",
                "conjunctive-participle", "auxiliary"}


@dataclass
class Label:
    tags: list[str] = field(default_factory=list)
    lead: list[str] = field(default_factory=list)  # lit. / fig., printed before the meaning
    subjects: list[str] = field(default_factory=list)
    name: str = ""  # "n. ap. of …": an appellation or epithet
    form: str = ""  # what kind of form "… of X" makes: v.n., pret., pl. …
    origin: str = ""

    @property
    def word_class(self) -> bool:
        return bool(WORD_CLASSES & set(self.tags))


def read_label(text: str) -> Label | None:
    """Interpret one italic run; ``None`` when any word of it is not a label."""
    words = re.findall(r"[A-Za-z]+\d?", text)
    if not words or re.search(r"[^A-Za-z0-9 .,:;/&()]", text):
        return None
    if words == ["i"]:
        words = ["n"]
    if words[0].lower() in {"u", "x", "r"} and len(words) > 1 and words[1].lower() in {"t", "i", "n"}:
        words[0] = "v"
    lab = Label()
    low = [w.lower() for w in words]
    i = 0
    while i < len(low):
        w, nxt = low[i], low[i + 1] if i + 1 < len(low) else ""
        step = 1
        if w == "v" and nxt in {"t", "i", "c", "n"}:
            step = 2
            if nxt == "n":
                lab.tags += ["noun"]
                lab.form = "verbal noun"
            else:
                lab.tags += ["verb", {"t": "tr", "i": "intr", "c": "caus"}[nxt]]
                if nxt == "c":
                    lab.form = "causative"
        elif w == "v" and nxt in {"adj", "a"}:
            step = 2
            lab.tags += ["participle"]
            lab.form = "adjectival form"
        elif w == "p" and nxt in {"p", "pl", "pls", "p1"}:
            step = 2
            lab.tags += ["conjunctive-participle"]
            lab.form = "past participle"
        elif w == "p" and i == 0 and len(low) == 1:
            lab.tags += ["conjunctive-participle"]
            lab.form = "past participle"
        elif w in {"or", "and"}:
            pass
        elif w == "with" and nxt in {"dat", "acc", "gen", "loc", "abl"}:
            step = 2
            lab.lead.append(f"(with {nxt}.)")
        elif w in {"lit", "fig"}:
            lab.lead.append(w + ".")
        elif w == "ord":
            lab.lead.append("ordinarily")
        elif w == "nat" and nxt == "hist":
            step = 2
            lab.subjects.append("natural history")
        elif w == "men" and nxt == "phil":
            step = 2
            lab.subjects.append("philosophy")
        elif w in {"port", "eng", "sans"} and (lab.tags or nxt):
            lab.origin = ORIGINS[w]
        elif w in SUBJECTS:
            lab.subjects.append(SUBJECTS[w])
        elif w in SIMPLE:
            lab.tags += SIMPLE[w]
            lab.name = lab.name or {"ap": "appellation", "ep": "epithet"}.get(w, "")
            if w in {"pret", "pl", "p1", "acc", "dat", "gen", "voc", "abl", "loc", "fem", "mas",
                     "imp", "pres", "hon", "res", "inter", "neg", "emp"} and not lab.form.startswith("adj"):
                lab.form = {"p1": "pl", "imp": "imperative", "mas": "masculine", "fem": "feminine",
                            "hon": "honorific", "res": "honorific", "inter": "interrogative",
                            "neg": "negative", "emp": "emphatic"}.get(w, w)
        else:
            return None
        i += step
    lab.tags = list(dict.fromkeys(lab.tags))
    if {"verb", "noun"} <= set(lab.tags) and lab.form == "verbal noun":
        lab.tags.remove("verb")
    return lab


# ------------------------------------------------------------------ markup

STOPS = re.compile(r"\b(viz|ap|ep|arith|astr|Chr|Er|sp|var|fr|(?<!-)lit|(?<!of )fig),(?= )")


def flatten(body: str) -> str:
    """Markup to one line of text: ⟦Sinhala⟧, ‹italic›, everything else plain."""
    body = re.sub(r"</?(?:span|b|p)\s*>|<NOTE[^>]*>[\s*]*</NOTE>|<\?>|</>", "", body)
    body = re.sub(r"<br\s*/?>", " ", body).replace("&c;", "&c.").replace("&amp;", "&")
    body = body.replace("???", "…").replace("/?/", "…")
    body = re.sub(r"<sl>(.*?)</sl>", lambda m: "⟦" + clean(m[1]).strip() + "⟧", body, flags=re.S)
    body = re.sub(r"<i>(.*?)</i>", lambda m: "‹" + m[1].strip() + "›", body, flags=re.S)
    body = re.sub(r"<[^>]*>", "", body).replace("\u00a0", " ").replace("\u00ad", "").replace("\ufeff", "")
    body = re.sub("(?<![\u0d80-\u0dff])\u200d|\u200d(?![\u0d80-\u0dff])", "", body)
    body = re.sub(r"\s+", " ", body).strip()
    body = STOPS.sub(r"\1.", re.sub(r"(?<=[a-z])>|/$", "", body))
    body = re.sub(r"\s*\bpert\b\.?›", "› pert.", body).replace("‹›", "")
    body = re.sub(r"\bpert\b[\s.,:]*(?=(?:or |to or )?(?:to|according|thereto)\b)", "pert. ", body)
    body = re.sub(r"(⟦[^⟧]*⟧)|([\u0d80-\u0dff][\u0d80-\u0dff\u200d·]*(?:[ ,]+[\u0d80-\u0dff][\u0d80-\u0dff\u200d·]*)*)",
                  lambda m: m[1] or f"⟦{clean(m[2])}⟧", body)
    body = re.sub(r"⟧\s*⟦", " ", body).replace("⟦⟧", "").replace("‹›", "")
    body = re.sub(r"\(‹([^‹›()]*)\)([;,.]*)›", r"(‹\1›)\2", body)  # (<i>Legum.)</i>
    body = re.sub(r"›\s*\.", ".›", body)
    body = re.sub(r"‹n\. ap\.?›", "‹n.› ap.", body).replace("‹ap.›", "ap.")
    body = re.sub(r"› ?‹", " ", body).replace("p. pl. pas.", "p. pl.")
    # Punctuation and unpaired brackets belong outside the Sinhala run: ⟦ගෙය.⟧ → ⟦ගෙය⟧.
    body = re.sub(r"([.,;:]+)⟧", r"⟧\1", body)
    body = re.sub(r"⟦([.,;:]+)\s*", r"\1 ⟦", body)
    body = re.sub(r"⟦([^⟦⟧()]*)\(([^⟦⟧()]*)⟧", r"⟦\1⟧ (⟦\2⟧", body)
    body = re.sub(r"⟦([^⟦⟧()]*)\)([^⟦⟧()]*)⟧", r"⟦\1⟧) ⟦\2⟧", body)
    body = re.sub(r"[,;.]?\s*⟦[\s,;.]*⟧", "", body)
    body = re.sub(r"\bSeen (?=⟦)|\bSee, (?=⟦)|(?:(?<=[.;] )|(?<=^, ))see, (?=⟦)", "See ", body)
    body = re.sub(r"^([\s,]*(?:‹[^›]*›[\s,.]*)?(?:(?:[A-Z][a-z]?|poe|col|cont)\.\s*|[Aa]nother form\s*|also\s*)?(?:for|of)), (?=⟦)", r"\1 ", body)
    body = re.sub(r"\bpert\b[ .,:]*(?=(?:of )?⟦)", "‹pret.› ", body)
    body = re.sub(r"^([\s,]*‹[^›]*› (?:or|and)) (a|ad|n)\b[.,]?(?= See\b| ?\(⟦|, [a-z])", r"\1 ‹\2.›", body)
    body = re.sub(r"^([\s,]*‹[^›]*›) (?:or|and) as (?=‹)", r"\1 or ", body)
    body = body.replace("prêt ⟦", "‹pret.› ⟦").replace("E. and of P. of ⟦", "E. and P. of ⟦").replace("E. and poetical for ⟦", "E. for ⟦").replace("P. of for ⟦", "P. for ⟦")
    body = re.sub(r"\bof (?:mas|obs)\. (?=⟦)", "of ", body).replace("for to ⟦", "for ⟦")
    body = re.sub(r"\bfr (?=⟦)", "fr. ", body)
    body = re.sub(r" ?\bIdem›", "›; the same", body)
    body = re.sub(r"\bIdem\b", "the same", body).replace("‹›", "")
    body = re.sub(r"\(p\. \d+\)", "", body)
    body = re.sub(r"\bR[.,] ?C\b[.,]?", "R. C.", body)
    body = re.sub(r"\bB\. ?P\b(?!\.)", "B. P.", body)
    body = re.sub(r"\bft\. ?(?=⟦)", "fr. ", body).replace("‹i.› e.", "i.e.").replace("‹i. e.›", "i.e.")
    body = re.sub(r"^([\s,]*)‹[nu]\.?› ?([ti])\. (?=to )", r"\1‹v. \2.› ", body)
    body = re.sub(r"‹v\.?›[.,]? ?‹([itnc])\.?›", r"‹v. \1.›", body)  # one label in two italic runs
    body = re.sub(r"^([\s,]*)‹(v\.(?: ?[tic]\.)?) ?pret\.?›[\s,.]*(?=⟦)", r"\1‹\2›; ‹pret.› ", body)
    # "‹indef.› ⟦X⟧, ‹n.› …": another form of the headword, printed before the label
    body = re.sub(r"^([\s,]*)(‹(?:indef|pl)\.?›)[\s,.]*(⟦[^⟧]*⟧)[\s,]*(‹(?:n|a)\b.*?)[\s.]*$", r"\1\4; \2 \3", body)
    body = re.sub(r"^([\s,]*)‹[nu]\. ?([ti])\.?›\.? ?(?=to )", r"\1‹v. \2.› ", body)
    body = re.sub(r"^([\s,]*)‹v\. ?e\.?›\.? ?(?=to )", r"\1‹v. c.› ", body)
    body = re.sub(r"^([\s,]*)‹v\. ?n\. ?[ti]\.?›\.? ?", r"\1‹v. n.› ", body)
    body = re.sub(r"‹p\.› ?p[il1]\.", "‹p. pl.›", body)
    body = re.sub(r"(‹pl\.›)\s*(?:[.…]+\s*|-)⟦-?", r"\1 ⟦-", body)
    body = re.sub(r"\bfem of (?=⟦)", "‹fem.› of ", body).replace("a sp, of", "a sp. of").replace("a spe. of", "a sp. of")
    body = re.sub(r"(‹[^›]*\b(?:gen|acc|dat|abl|loc|voc|nom)\.?›) case,? (?=(?:of|for)\b)", r"\1 ", body)
    body = re.sub(r"\bEr,(?= for\b)", "Er.", body).replace("cont, of", "cont. of").replace("P. fr. Sans.", "P., fr. Sans.")
    body = re.sub(r"\((?:Fr\.|From) (?=(?:[A-Z]\. )?⟦)", "(fr. ", body)
    body = re.sub(r"\((v\. ?[cnti]\.|pl\.|pret\.|fem\.) of ⟦", r"(‹\1› of ⟦", body)
    body = re.sub(r"\be\. g\b", "e.g", body)
    body = re.sub(r"^([\s,.:]*(?:‹[^›]*›[\s,.:]*)?)C[.,]? ?En[.,]*\s*", r"\1(endemic to Ceylon) ", body)
    body = re.sub(r"\bC[.,] ?En\b[.,]?", "endemic to Ceylon", body)
    # ‹v. i. (dat.›) → ‹v. i.› (‹dat.›)
    body = re.sub(r"‹([^‹›()]*)\(([^‹›()]*)›\s*\)", r"‹\1› (‹\2›)", body)
    body = re.sub(r"\(‹([^‹›()]*)\)›", r"(‹\1›)", body)
    body = re.sub(r"‹([^›]*)›", lambda m: split_label(m[1]), body)
    return re.sub(r"\s+", " ", body).replace("‹›", "").strip()


def split_label(text: str) -> str:
    """‹a. pert.› → ‹a.› pert.; ‹Iste; pl.› → Iste; ‹pl.›: italics that run on past the label."""
    if read_label(text) is None:
        tokens = re.findall(r"\S+\s*", text)
        for k in range(len(tokens) - 1, 0, -1):
            first, last = "".join(tokens[:k]).strip(), "".join(tokens[k:]).strip()
            lab = read_label(first)
            if first.endswith((".", ",")) and lab is not None and (lab.word_class or lab.form):
                return f"‹{first}› {last}"
            lab = read_label(last)
            if first.endswith(";") and lab is not None and (lab.word_class or lab.form):
                return f"{first} ‹{last}›"
    return f"‹{text}›"


S = r"⟦[^⟧]*⟧"
SLIST = rf"{S}(?:\s*(?:,|;|and|or|&)?\s*{S})*"
SEP = r"[\s,;:.]*"


@dataclass
class Head:
    text: str  # Sinhala, with · at Carter's joints
    tags: list[str] = field(default_factory=list)  # only when its label differs from the first head's


@dataclass
class Link:
    kind: str  # see, erroneous, colloquial, contraction, for, elu, pali, form
    targets: list[str]
    label: str = ""


@dataclass
class Article:
    heads: list[Head] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    gloss: str = ""
    etymology: list[str] = field(default_factory=list)
    paradigm: list[tuple[str, str]] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    also: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)
    equivalents: list[str] = field(default_factory=list)
    from_es: bool = False  # Carter's mark for a word of his English–Sinhalese dictionary
    flags: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    same: bool = False  # "the same", "as above": the meaning is that of the article before


def words(group: str) -> list[str]:
    """The separate Sinhala words or phrases of one or more ⟦…⟧ runs."""
    out = []
    for run in re.findall(r"⟦([^⟧]*)⟧", group):
        out += [w.strip(" .,;:") for w in re.split(r"[,;]|\s&\s", run)]
    return [w for w in out if w]


def roman(text: str) -> str:
    """Romanise every ⟦…⟧ run of a stretch of prose, in italics."""
    def one(m):
        parts = [p.strip() for p in m[1].split(",")]
        return ", ".join(f"<i>{romanise(p.replace(JOINT, '-'))}</i>" for p in parts if p)
    return re.sub(r"⟦([^⟧]*)⟧", one, text)


# ------------------------------------------------------------------ the opening of a body

RELATIONS = [
    ("erroneous", r"(?:is\s+)?(?:an?\s+)?[Ee]rr?(?:on(?:eous(?:ly)?)?)?\.?(?:\s+form)?\s*(?:for|of)\.?"),
    ("colloquial", r"(?:the\s+)?(?:[Cc]ol(?:loquial(?:ly)?)?|[Oo]rd|ordinarily|usually|commonly|vulgarly)\.?(?:\s+form)?\s*(?:for|of)\.?"),
    ("contraction", r"(?:a\s+)?[Cc]on(?:t|tr|traction|tracted)\.?(?:\s+form)?\s*(?:for|of|from|fr\.)"),
    ("elu", r"(?:E|Elu)\.?\s*(?:(?:and|&)\s*P\.?\s*)?(?:form\s*)?(?:of|for)\.?"),
    ("pali", r"P(?:ali)?\.?\s*(?:form\s*)?(?:of|for)\.?"),
    ("see", r"(?:\(?=|a(?=\s*⟦[^⟧]*⟧\.?$)|as(?=\s*⟦[^⟧]*⟧\s*(?:[;:]|\.?$))|(?:[Tt]he\s+)?[Ss]ame\s+as|[Ss]ee\.?(?:\s+also|\s+under|\s+the\s+next)?|[Ss]se)"),
    ("for", r"(?:(?:[Aa]nother|old|poetical|provincial|a provincial|older|correct|vulgar)\s+form\s+(?:of|for)|[Ff]or(?:\s+the\s+usual|\.)?)"),
]
LINK = re.compile(
    "(?:" + "|".join(f"(?P<k{i}>{pat})" for i, (_, pat) in enumerate(RELATIONS)) + "|(?P<of>of|[Ff]r\\.|from))"
    rf"\s*(?P<src>(?:(?:P|Sans|S|E|T)\.?\s*)?)(?P<words>{S}(?:\s*(?:,\s*)?(?:and(?:\s+sometimes)?(?:\s+(?:of|for))?|or(?:\s+(?:properly|of|col\.))?|&)?\s*{S})*)"
    r"(?P<etc>\s*,?\s*&c\.?)?"
)
ORIGIN = re.compile(r"\(?(?:(?:fr|from)\.?\s+)?(?:(E|P|S|T|D|Eng|Port|Sans|Malay(?=:))\b\.?|(Elu|Pali|Tamil|Dutch|English|Portuguese)\b\.?(?! ?[a-z]))\)?"
                    r"(?=\s*(?:[,;:.]|$|⟦|‹|[a-z]))")
LANG = {"E": "Elu", "Elu": "Elu", "P": "Pali", "Pali": "Pali", "S": "Sinhalese", "T": "Tamil",
        "Tamil": "Tamil", "D": "Dutch", "Dutch": "Dutch", "Eng": "English", "English": "English",
        "Port": "Portuguese", "Portuguese": "Portuguese", "Sans": "Sanskrit", "Hindi": "Hindi",
        "Malay": "Malay"}


def matching(text: str, start: int) -> int:
    """Index of the bracket that closes the one at ``start``; -1 when DSAL lost it."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def closed(text: str) -> str:
    """A quoted meaning without the punctuation that ends the bracket."""
    text = text.strip(" ,")
    return text if text.endswith("etc.") else text.rstrip(" ,.")


def analysis(content: str) -> str:
    """Carter's bracketed account of a word, e.g. ``⟦වි⟧ emp., ⟦ද්රාවක⟧ fusing``."""
    text = expand(content)
    text = re.sub(r"⟧\s*:\s*(?=[,)\s]|$)", "…⟧", text)  # his sign for a component cut short
    text = re.sub(r"(?<=[\u0d80-\u0dff]):\s+(?=[\u0d80-\u0dff])", "…⟧, ⟦", text)
    text = re.sub(r"[‹›]", "", text)
    out = []
    pos = 0
    for m in re.finditer(r"⟦[^⟧]*⟧", text):
        out.append(text[pos:m.start()])
        out.append(roman(m[0]).replace("…</i>", "…</i>"))
        pos = m.end()
        # the English meaning printed directly after the word runs to the next Sinhala word
        g = re.match(r"\s*([a-z][^⟦;()]*?)(?=\s*(?:,?\s*(?:\b(?:and|or|of|for|from|in|with)\b\s*)?⟦|[;()]|:|$))", text[pos:])
        if g and not re.match(r"(?:emphatic|privative|or|and|for|of|from|in|by|as|expletive|with|is|not|to form|etc|past participle|participle|plural|feminine|causative)\b", g[1]):
            kind = re.match(r"((?:(?:adj\.? )?(?:prefix|suffix|affix)|adj\.)[,:]?)\s*(?:signifying\s+)?", g[1])
            meaning = g[1][kind.end():] if kind else g[1]
            out.append((f", {kind[1].strip(' ,:')}" if kind else "") + (f" ‘{closed(meaning)}’" if closed(meaning) else ""))
            pos += g.end()
    out.append(text[pos:])
    text = re.sub(r"</i>(?=\s+(?:Elu|Pali|Sanskrit|Tamil|Portuguese|Dutch|English)\b)", "</i>,", "".join(out))
    return tidy(re.sub(r"(?<=[A-Za-z])(?=<i>)|(?<=</i>)(?=[A-Za-z(])", " ", text))


# ------------------------------------------------------------------ English text

EXPAND = [
    (r"\b[Aa]n? ap\. of\b", "an appellation of"), (r"\b[Aa]p\. of\b", "appellation of"), (r"\b[Aa]p\. and ep\. of\b", "appellation and epithet of"),
    (r"\b[Ee]p\. and ap\. of\b", "epithet and appellation of"), (r"\b[Ee]p\. of\b", "epithet of"),
    (r"\b[Aa]ps\. of\b", "appellations of"), (r"\bap\.(?=[,;) ]|$)", "appellation"), (r"\bep\.(?=[,;) ]|$)", "epithet"),
    (r"\b([Pp])ert\. (?=to\b|or to\b|or according|thereto)", r"\1ertaining "), (r"\bpert\.", "pertaining to"),
    (r"\b(a|the|this|that|one|another|same|some|any|large|small|poisonous|wild|common|foreign|particular|different|other) sp\.", r"\1 species"),
    (r"\bsp\. of\b", "species of"), (r"\bsp\.|(?<=[;,] )sp(?= (?:the|any|as)\b)|\bsp(?= the\b)", "specially"), (r"\bspp\.", "species"),
    (r"\bB\. ?P\.(?:s\b\.?)?", "Buddhist priest"), (r"\bR\. ?C\.", "Roman Catholic"), (r"\bChr\.", "Christian"),
    (r"\bH\. [Mm]yth\.", "Hindu mythology"), (r"\bB\.(?= |$|,)", "Buddhist"), (r"\bH\.(?= |$|,)", "Hindu"),
    (r"&c\.?", "etc."), (r"\be\. ?g\.,?", "e.g."), (r"\bE\. ?g\.,?", "e.g."), (r"\bi\. ?e\.,?", "i.e."),
    (r"\bemp\.", "emphatic"), (r"\bpriv\.", "privative"), (r"\bexp\.", "expletive"), (r"\bexcl\.", "exclamation"),
    (r"\bfr[.,]", "from"), (r"\bfr (?=⟦|the |root)", "from "), (r"\bSans\b\.?", "Sanskrit"), (r"\bEng\.", "English"),
    (r"\bPort\.", "Portuguese"), (r"\bT\. (?=⟦)", "Tamil "), (r"\bP\. (?=⟦)", "Pali "), (r"\bE\.? (?=of ⟦|for ⟦)|(?<![NS]\. )\bE\. (?=⟦)", "Elu "),
    (r"(?<=\()((?:cf\. |cp\. |from |fr\. )?)([TDPS])\. (?=[a-z])", lambda m: m[1] + LANG[m[2]] + " "), (r"\bCh\. ?E\.", "(Church of England)"),
    (r"\bin comp\.", "in compounds,"), (r"\bcl\.", "(classical)"),
    (r"\bS\. (?=⟦|[a-z]{3})", "Sinhalese "), (r"\bconst\.", "constellation"), (r"\bD\. (?=⟦)", "Dutch "), (r"\brt\.?(?= )", "root"), (r"\b[Cc]p\.", "cf."),
    (r"\bopp\. to\b", "opposed to"), (r"\bq\. ?v\.", ""), (r"\bindef\.", "indefinite"), (r"\bneg\.", "negative"),
    (r"\bp\. ?p[l1]?\.", "past participle"), (r"\bsuf\.", "suffix"), (r"\baff\.", "affix"), (r"\bpl\.", "plural"), (r"\bsg\.", "singular"), (r"\bsing\.(?= of\b)", "singular"),
    (r"\bL\. (?=[a-z])", "Latin "), (r"\b[Ee]r\. (?=for)", "erroneous "), (r"\bViz\.", "viz."),
    (r"\bfem\.", "feminine"), (r"\bmas\.", "masculine"), (r"\bdat\.", "dative"), (r"\bacc\.", "accusative"),
    (r"\bgen\.", "genitive"), (r"\bcol\.", "colloquial"), (r"\bcont\.", "contracted"), (r"\ber\.", "erroneous"),
]


def expand(text: str) -> str:
    for pattern, new in EXPAND:
        text = re.sub(pattern, new, text)
    return text


def unpaired(text: str) -> str:
    """Drop round brackets that have no partner."""
    keep, open_ = [True] * len(text), []
    for i, ch in enumerate(text):
        if ch == "(":
            open_.append(i)
        elif ch == ")":
            if open_:
                open_.pop()
            else:
                keep[i] = False
    for i in open_:
        keep[i] = False
    return "".join(ch for ch, k in zip(text, keep) if k)


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\(\s*[,;:.]*\s*\)", " ", text)
    text = re.sub(r"\s+([,;:.)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", lambda m: ";" if ";" in m[0] else (":" if ":" in m[0] else ","), text)
    text = re.sub(r"(?<!\.)\.\s*\.(?!\s*\.)", ".", text)  # the full stops before and after a Sinhala word left out
    text = re.sub(r"([,;:])\s*\.(?=\s|$)", ".", text)
    text = re.sub(r"\.\s*([,;:])", lambda m: "." + m[1] if re.search(r"(?:etc|e\.g|i\.e|viz|lit|fig|cf)$", text[:m.start()]) else m[1], text)
    text = re.sub(r"([,;:])(?=[^\s,;:.)’”])", r"\1 ", text)
    text = re.sub(r"\betc\.(?:(?:[\s.,;:]*etc\.)+|\.(?!\.))", "etc.", text)
    text = re.sub(r"\s+", " ", unpaired(text)).strip(" ,;:—–")
    text = re.sub(r"([,;:])(?:\s*[,;:])+", lambda m: ";" if ";" in m[0] else (":" if ":" in m[0] else ","), text)  # around what has just gone
    text = re.sub(r"[,;:][\s.,;:]+$", "", text)
    return unstopped(text).strip()


def unstopped(text: str) -> str:
    """Without the full stop at the end, unless it belongs to an abbreviation."""
    if text.endswith(".") and not re.search(r"(?:etc|viz|lit|fig|R\.C|B\.C|A\.D|P\.M|Oct|Dec|Sept)\.$", text):
        return text[:-1].rstrip(" ,;:")
    return text


# ------------------------------------------------------------------ headwords

AKSHARA = re.compile("[\u0d85-\u0d96\u0d9a-\u0dc6](?:\u0dca\u200d?[\u0d9a-\u0dc6])*[\u0dca\u0dcf-\u0ddf\u0df2\u0df3]?[\u0d82\u0d83]?")


def other_ending(word: str, ending: str) -> str:
    """``word`` with the ending Carter brackets after it: ගැහැණි(නී) → ගැහැනී, but වාරි(ය) → වාරිය."""
    stem, joint, last = word.rpartition(JOINT)
    a, b = AKSHARA.findall(last), AKSHARA.findall(ending)
    if not a or not b or ending.startswith(JOINT):
        return word + ending
    tail = a[-len(b):] if len(a) >= len(b) else []
    same = [plain(x)[:1] == plain(y)[:1] for x, y in zip(tail, b)]
    bare = [x.endswith("්") and y.endswith("්") for x, y in zip(tail, b)]
    if tail and all(s or t for s, t in zip(same, bare)):
        return stem + joint + "".join(a[:-len(b)]) + ending
    return word + ending


def parts_of(head: str) -> tuple[str, list[str]]:
    """A heading without the bracket that names its parts: කඳල (කඳ අල). An ending in brackets stays: ගුගුල්(ලු)."""
    found: list[str] = []

    def take(m):
        text = re.sub(r"(?<=[\u0d9a-\u0ddf\u0d82\u0d83])\s*(?=[\u0d85-\u0d96])|\s+", " ", clean(m[1]).strip())
        if not re.search("[A-Za-z?,]", text) and (" " in text or re.match("[\u0d85-\u0d96]", text)):
            found.append(" + ".join(f"<i>{romanise(x)}</i>" for x in text.split()))
            return " "
        return m[0]
    return re.sub(r"\(([^()]*)\)", take, head).strip(" ,"), found


def split_heads(head: str) -> list[str]:
    """The spellings Carter prints before the grammar label, each written out in full."""
    text = re.sub(r"\s+", " ", clean(head)).strip(" .,;'")
    text = re.sub(r"\s*\.{2,}\s*", " … ", text)  # an interrogative in two parts: කතම … ද
    text = re.sub(rf"\s*{JOINT}\s*", JOINT, text)
    pieces = [p.strip(" ,;.'") for p in re.split(r"\s*[,;]\s*(?:or\s+)?|\s+or\s+|(?<=[\u0dcf-\u0ddf\u0dca\u0d9a-\u0dc6])\.\s*(?=[\u0d80-\u0dff])", text)]
    out: list[str] = []
    for piece in (p for p in pieces if p):
        if out and re.match(rf"-?{JOINT}|-", piece):
            parts = out[0].split(JOINT)
            new = piece.lstrip("-" + JOINT)
            k = new.count(JOINT) + 1
            piece = JOINT.join(parts[:-k] + [new]) if len(parts) > k else (JOINT.join(parts[:-1] + [new]) if len(parts) > 1 else new)
        m = re.match(r"^([^()]*[^()\s])\s*\(([^()]*)\)([^()]*)$", piece)
        if m and SINHALA_ONLY.match(m[2]):
            alt = other_ending(m[1], m[2]) + m[3]
            out += [m[1] + m[3], alt]
        else:
            out.append(piece)
    return list(dict.fromkeys(joined(p).replace("…", "...") for p in out))


def plain(text: str) -> str:
    return loose(text).translate(str.maketrans("ඟඳඹඬ", "ගදබඩ"))


SINHALA_ONLY = re.compile("^[\u0d80-\u0dff\u200d·]+$")


# ------------------------------------------------------------------ whole articles

PARADIGM = {"pl", "p1", "pls", "sg", "pret", "pre", "prat", "acc", "dat", "gen", "voc", "nom", "loc", "abl",
            "imp", "indef", "indet", "fem", "mas", "neu", "p", "v", "n", "c", "pres", "adj", "hon", "res",
            "neg", "inter", "case", "part", "t", "i", "col", "ord", "poe", "obs", "a"}


def paradigm_label(text: str) -> str:
    """``pl.``, ``v. n.``, ``p. pl.`` … as a note label; empty when the italics are something else."""
    low = [w.lower() for w in re.findall(r"[A-Za-z]+\d?", text)]
    if not low or any(w not in PARADIGM for w in low):
        return ""
    out = {("v", "n"): "v.n.", ("p", "pl"): "p.p.", ("p", "p"): "p.p.", ("v", "c"): "caus.",
           ("v", "adj", "pret"): "pret. adj.", ("v", "adj", "pres"): "pres. adj.", ("v", "adj"): "verbal adj.",
           ("n", "pl"): "pl.", ("n", "fem"): "fem.", ("n", "mas"): "masc.", ("indef",): "indef.",
           ("indet",): "indef.", ("p1",): "pl.", ("pls",): "pl.", ("pre",): "pret.", ("prat",): "pret.",
           ("mas",): "masc.", ("col",): "colloquial", ("ord",): "ordinarily", ("poe",): "poetic", ("obs",): "obsolete",
           ("v", "i"): "intr.", ("v", "t"): "tr.", ("a",): "adj.", ("adj",): "adj."}
    if tuple(low) in out:
        return out[tuple(low)]
    if low in (["n"], ["v"], ["c"], ["p"], ["t"], ["i"], ["part"], ["case"]):
        return ""
    return " ".join({"mas": "masc.", "p1": "pl.", "indet": "indef."}.get(w, w + ".") for w in low if w not in {"n", "case"})


PAR = re.compile(rf"[\s,;:.]*(?:(?:also|and)\s*)?(?:(?:‹(?P<it>[^›]*)›(?:\s*(?:or|and|,)\s*‹(?P<it2>[^›]*)›)?|\b(?P<pl>pl|pret|v\. ?n|p\. pl|acc|dat|indef)\.)\s*[,:]?\s*)(?P<w>{SLIST})(?P<etc>\s*,?\s*&c\.?)?")
REF = re.compile(rf"[\s,;:.(—–-]*(?:\b[Ss]ee\.?(?:\s+also|\s+under|\s+the\s+next|\s+below|\s+above)?|\b[Ss]se|\b[Cc]p\.|\bcompare)\s*(?P<w>{SLIST})(?P<etc>\s*,?\s*&c\.?)?(?P<below>\s+(?:above|below))?(?:\s*,?\s*‹(?:n|a|v|ad|adj)\.?[^›]*›(?=[\s.,;)]*(?:$|[),;.])))?\s*\)?")
ALSO = re.compile(rf"[\s,;:.(]*\b[Aa]lso\s*(?:=|written|spelt)?\s*(?P<w>{SLIST})(?:\s*,?\s*&c\.?)?\s*(?=[.,;:)]|$)\)?")
ALSO_FOR = re.compile(rf"[\s,;:.(]*(?:(?:\b[Uu]sed\s+)?\b[Aa]lso(?:\s+used)?|\bUsed)\s+for\s+(?P<w>{SLIST}(?:\s*;\s*and\s+{SLIST})*)(?:\s*&c\.?)?\s*(?:,?\s*(?:which see|for which(?: see)?|‹q\. ?v\.?›))?(?=\s*(?:[;:.)]|$))")
BARE_SEE = re.compile(r"[\s,;:(]*(?:\bwhich latter see|\b[Ss]ee,?\s+(?:‹[^›]*›|adj\.?|above|below|the above|next word|preceding|the preceding|the following|the next(?: word)?)(?: also)?\.?|\bq\. ?v\.|\bwhich see|\b[Ss]ee under)\)?")
# A Sinhala word is part of the English phrase only after one of these; anywhere else it is a
# synonym that Carter adds to the meaning. The first group may be followed by a comma or colon.
GOVERN = re.compile(r"(?:(?<![\w'’-])(?:viz|as|called|namely|named|e\. ?g|cl|rt|fr|Sans|Sanskrit|(?<!B\. )(?<!B\.)P|T|E|S|D|Port|Eng|syn?|cp|cf)[.,:]*"
                    r"|(?<![\w-])(?:of|for|is|are|was|like|with|from|to|by|in|on|upon|through|into|between|before|after|under|over|beneath|"
                    r"than|which|that|when|makes?|means|becomes|surround(?:ing|s)?|preced(?:ing|es)|the|an?|words?|letters?|sounds?|vowels?|"
                    r"consonants?|nasal|sign|prefix|suffix|affix|root|name|Rishi|thus:?|also|both|not|properly|instead|either|see)"
                    r"|\b(?:the|his|her|its|of|from)\s+(?:[\w-]+\s+){0,3}(?:month|kings?|sage|wife|sons?|god|goddess|river|mountains?|sea|poet|"
                    r"serpent|saint|planet|prince|elephant|tree|plant)"
                    r"|[=\"“'‘\[+])\s*$", re.I)
NUMERAL = re.compile(r"(?:of|to|about|or|is|are|contains|containing|every)\s+(?:two|three|four|five|six|seven|eight|nine|ten|twelve|sixteen|twenty|thirty|forty|sixty|eighty|hundred)\s*$")
ANALYTIC = re.compile(r"\s*(?:(?:Sans|P|E|T|D|Port|Eng|S)\b[.,]?\s*)?(?:(?:fr|from|er|for|same as)\b[.,]?\s*)?(?:for\s*)?⟦")


def main_gloss(text: str, art: Article) -> str:
    """The English meaning: grammar, cross-references and Sinhala synonyms taken out."""
    if re.search(r"\[Can be used in the singular form[^]]*\]", text):
        art.flags.append("collective singular")
        text = re.sub(r"\s*\[Can be used in the singular form[^]]*\]", "", text)
    text = re.sub(r"\[([^][]*)\]", r"(\1)", text)
    text = re.sub(r"[][]", " ", text)
    text = re.sub(r"‹[^›]*›\s*&c\.,? as above\.?", "", text)
    if m := re.search(r"[\s;,.]*‹pl\.?›\s*the same\b", text):
        art.notes.append("pl. the same")
        text = text[:m.start()] + text[m.end():]

    # inflected forms: ‹pl.› ⟦…⟧, ‹pret.› ⟦…⟧
    def take(m):
        labels = [paradigm_label(x) for x in (m["it"] or m["pl"], m["it2"]) if x]
        if not all(labels):
            return m[0]
        art.paradigm.append((", ".join(labels), m["w"] + (" &c." if m["etc"] else "")))
        return ";"
    text = PAR.sub(take, text)

    def ref(m):
        art.refs += words(m["w"])
        return ";"
    text = REF.sub(ref, text)
    text = re.sub(rf"^[\s,;:.]*(?:[Tt]he )?[Ss]ame as\s*(?P<w>{SLIST})(?=\s*[,;:.]|\s*$)", ref, text)

    def other(m):
        art.notes.append("also for " + roman(m["w"]))
        art.links.append(Link("also for", words(m["w"])))
        return ";"
    text = ALSO_FOR.sub(other, text)

    def also(m):
        art.also += words(m["w"])
        return ";"
    text = ALSO.sub(also, text)
    text = re.sub(rf"\s*‹cl\.›\s*({S})", r", \1", text)  # a literary synonym
    def corrected(m):
        art.notes.append("correctly " + roman(m[1]))
        return ";"
    text = re.sub(rf"[\s,;:.(]*‹cor\.›\s*({S})\)?", corrected, text)

    def inner(m):
        """"…; also Er. for ⟦X⟧", "…; ‹n. pl.› of ⟦X⟧, poems": what else the spelling is."""
        if text.count("(", 0, m.start()) > text.count(")", 0, m.start()):
            return m[0]
        if m["lab"]:
            lab = read_label(m["lab"])
            if lab is None or not (lab.form or lab.word_class):
                return m[0]
            what = expand(re.sub(r"\s+", " ", m["lab"]).strip()) + " of"
        else:
            rel = LINK.fullmatch(m["rel"].strip())
            k = next((i for i in range(len(RELATIONS)) if rel and rel.group(f"k{i}")), None)
            if k is None or RELATIONS[k][0] in {"see", "for"}:
                return m[0]
            if not re.search("[a-z]{3}", text[:m.start()]):
                relation(rel, art, Label())  # nothing before it: this is what the headword is
                return ";"
            what = {"erroneous": "erroneous for", "colloquial": "colloquial for", "contraction": "contraction of",
                    "elu": "Elu form of", "pali": "Pali form of"}[RELATIONS[k][0]]
        art.notes.append(f"also {what} " + roman(m["w"] or m["w2"]))
        return ";"
    text = re.sub(rf"(?:[\s;:.,]*\b(?:also|or|and)\s+|[\s;:.]+|,\s*)(?:‹(?P<lab>[^›]*)›\s*of\s*(?P<w>{SLIST})|(?P<rel>(?:(?:E|P|Er|er|Col|col|Cont|cont)\.\s*(?:(?:and|&)\s*P\.\s*)?(?:for|of|from))\s*(?P<w2>{SLIST})))",
                  inner, text)
    text = BARE_SEE.sub(";", text)
    text = bracket_groups(text, art)
    text = drop_synonyms(text, art)

    def italic(m):
        lab = read_label(m[1])
        if lab is None or m[1] in {"x.", "u.", "i."} or "." not in m[1] and m[1] not in {"n", "a", "ad", "v", "adj", "pl", "adv", "gram"}:
            return m[1]  # Latin names, letters, foreign words
        if m[1].strip()[:2] in {"p", "p."} and re.search(r"[a-z] $", m.string[:m.start()]):
            return m[1] if re.match(r"\s*[a-z]", m.string[m.end():]) else m[1].rstrip(".")  # the letter p, or "p. ursinus"
        if lab.word_class or lab.form:
            art.flags.append("label inside")
            for tag in lab.tags:
                if tag not in art.tags:
                    art.tags.append(tag)
        kept.append(inner_label(m[1], lab))
        return f" \x01{chr(0xe100 + len(kept) - 1)}\x02 "
    kept: list[str] = []
    text = re.sub(r"\(\s*(‹[^›]*›)\s*\)", r"\1", text)
    text = re.sub(r"‹([^›]*)›", italic, text)
    text = roman(expand(text))
    text = re.sub(r"(?:^|(?<=[;,.]))\s*(" + "|".join(SUBJECTS) + r")\. (?=[a-z])", lambda m: f" ({SUBJECTS[m[1]]}) ", text)
    text = tidy(text)
    text = re.sub("\x01(.)\x02", lambda m: kept[ord(m[1]) - 0xe100], text)
    text = re.sub(r"(\((?:" + "|".join(set(SUBJECTS.values())) + r")\)),(?= )", r"\1", text)
    text = re.sub(r"[\s,;]*(?:\b(?:also|or|and)\s+)?\((?:n|a|adj|ad|v|n\. pl)\.?\)$", "", text)
    text = re.sub(r"^(?:etc\.[\s,;:.]*)+", "", text)  # "&c." after the headword
    text = re.sub(r"^=\s*|^\((?:n|a|adj)\.\)[;,]\s*|^or (?=[a-z(])|(?<!\.\.)(?:[;,:.]\s*)?\b(?:and|or)$|;\s*(?:also(?: as)?|as \([^()]*\) also)$|(?<=etc\.)[,:]?\s*see$|[:;]\s*see$", "", text).strip(" ,;")
    if re.fullmatch(r"(?:n|a|v|ad|adj|it|as|also|and)\.?|\((?:pl|sg)\.\)", text):
        text = ""  # what is left of "n. See X; as n. see Y"
    text = re.sub(r"^and the following\b[;:,.\s]*", "", text)
    if m := re.match(r"(?:the same(?=$|[;:.])|(?:the same |lit\. )?as above(?=$|[;:,.]))[;:,.\s]*", text, re.I):
        art.same = True
        text = text[m.end():]
    text = re.sub(r"[,;]?\s*(?:\((?:the same )?as above(?: and the next)?\)|\bas above(?=$|[,;]))[,;]?", "", text).strip(" ,;")
    # a label or "or ..." whose Sinhala words were left out
    text = re.sub(r"[,;:.\s]*(?:\b(?:also\s+)?(?:fig|lit)\.|(?:\(pret\.\)|\bor)\s*\.\.\.)$", "", text)
    # "destitute. poverty-stricken": a comma that DSAL typed as a full stop
    text = unstopped(text)
    return re.sub(r"(?<=[a-z]{3})(?<!etc)(?<!viz)(?<!lit)(?<!fig)(?<!nom)(?<!pers)\. (?=[a-z])", ", ", text)


def bracket_groups(text: str, art: Article) -> str:
    """Brackets inside a meaning: Sinhala synonyms go, accounts of a word join the etymology."""
    out, pos = [], 0
    while True:
        start = text.find("(", pos)
        if start < 0:
            return "".join(out) + text[pos:]
        end = matching(text, start)
        if end < 0:  # DSAL lost the closing bracket
            out.append(text[pos:start] + (", " if "⟦" in text[start:start + 12] else ""))
            pos = start + 1
            continue
        content = text[start + 1:end]
        out.append(text[pos:start])
        if re.fullmatch(rf"\s*(?:or|and|also)?\s*{SLIST}\s*(?:,?\s*&c\.?|…|\.\.\.)?\s*[.,]?\s*", content):
            out.append(", " + " ".join(re.findall(S, content)) + " ")
        elif "⟦" in content and ANALYTIC.match(content):
            art.etymology.append(analysis(content))
            if not re.search(r"[,;:.]\s*$", "".join(out)) and re.match(r"\s*[a-z]", text[end + 1:]):
                out.append(", ")
        elif "⟦" in content:
            out.append("(" + drop_synonyms(content, art) + ")")
        else:
            out.append(text[start:end + 1])
        pos = end + 1


OWN_MEANING = re.compile(rf"(?:\s*(?:or|,)\s*{S})*\s*,\s*[A-Z]?[a-z]")


def drop_synonyms(text: str, art: Article) -> str:
    out, pos, kept = [], 0, None
    for m in re.finditer(S, text):
        gap = text[pos:m.start()]
        before = re.sub(r"[‹›]", "", "".join(out) + gap).rstrip()
        after = text[m.end():]
        listing = kept is not None and re.fullmatch(r"[\s,;.]*(?:&c\.?)?[\s,;.]*(?:or|and|&)?\s*", gap)
        if listing:
            keep = kept
        elif GOVERN.search(before) or NUMERAL.search(before) or re.match(r"\s*=", after):
            keep = True
        elif kept and re.search(r"(?:\band|;)$", before) and OWN_MEANING.match(after):
            keep = True  # "viz. ⟦X⟧, observances, and ⟦Y⟧, prohibitions"
        elif re.search(r"\b(?:or|and)$", before):
            keep = not re.match(r"\s*(?:&c\.?\s*)?(?:[,;:.)]|$)", after)
            listing = not keep
        elif before.endswith((";", ".")) and " " in m[0].strip() and re.match(r"\s*:\s*[a-z]", after):
            keep = True  # a phrase with a meaning of its own
        elif re.search(r"[a-z]:$", before) and " " in m[0].strip() and re.match(r"\s*,\s*[A-Z]?[a-z]", after):
            keep = True  # "if: ⟦ඔහු එනවා නම්⟧, if he comes"
        elif not before or before[-1] in ",;:.)—–-…":
            keep = False
        else:
            keep = not re.match(r"\s*(?:&c\.?\s*)?(?:[,;:.)⟦—–-]|$)", after)
        if keep:
            out.append(gap + m[0])
        else:
            if listing:
                gap = re.sub(r"(?:\s*&c\.?)?[\s,;.]*(?:or|and|&)?\s*$", " ", gap)
            if not kept and re.match(r"\s+(?!(?:or|and|as|of|in|for|to|with|which|is|are|being|the|from|by|when|see|also|used)\b)[a-z]", after):
                gap = re.sub(r"(?<=[a-z)]), *$", "; ", gap)  # DSAL lost the mark after the synonym
            out.append(gap)
            art.equivalents += words(m[0])
        kept, pos = keep, m.end()
        if d := re.match(r"\s*(?:\.{3,}|…)", after):  # "of the teeth, regular and fine, ⟦දන්ත⟧...": the rest is understood
            pos += d.end() * (not keep)
        e = re.match(r"\s*&c\.?(?=\s*[.,;:)⟦]|\s*$)", after) if not keep else None
        if e:
            pos += e.end()
    return "".join(out) + text[pos:]


INNER = {"p1": "pl", "pls": "pl", "pre": "pret", "prat": "pret", "u": "n", "x": "v", "fam": "fem"}


USAGE = {"poe": "poetic", "col": "colloquial", "vul": "vulgar", "obs": "obsolete"}


def inner_label(text: str, lab: Label) -> str:
    if lab.subjects and not lab.tags:
        return "(" + ", ".join(lab.lead + lab.subjects) + ")"
    if lab.lead and not lab.tags:
        return " and ".join(lab.lead)
    if word := USAGE.get(text.strip(" ,;.")):
        return f"({word})"
    text = re.sub(r"[A-Za-z]+\d?", lambda m: INNER.get(m[0], m[0]), re.sub(r"\s+", " ", text.strip(" ,;")))
    return "(" + (text if text.endswith(".") else text + ".") + ")"


PLAIN_LABEL = re.compile(r"^[\s,;.]*((?:(?:inter|pron|gen|pres|pret|n|a|adj|ad|v|t|i|c|p|pl|fem|mas|conj|post|part|int|aff|suf|hon|res|col|indef|lit)\.\s*)+|(?:prefix|affix|suffix)(?=,))(?=\s*(?:of\b|or\b|signifying|⟦|‹|\(|,|[A-Za-z]))")
OTHER_FORM = re.compile(r"‹(?:pret|v\. ?n|p\. ?pl?|pl|fem|mas|imp|pres|inter)\.?›[\s,.]*⟦")
OPEN_ANALYSIS = re.compile(rf"\((?:\s*{S}[^⟦,]*,\s*(?=⟦))*{S}[^,⟦]*,")


def merge(old: Label, new: Label) -> None:
    old.tags += [t for t in new.tags if t not in old.tags]
    old.lead += [t for t in new.lead if t not in old.lead]
    old.subjects += [t for t in new.subjects if t not in old.subjects]
    old.form = old.form or new.form
    old.origin = old.origin or new.origin
    old.name = old.name or new.name


def relation(m: re.Match, art: Article, label: Label) -> None:
    """Record "E. of ⟦X⟧", "Er. for ⟦X⟧", "of ⟦X⟧" … as a link, and as etymology where it is one."""
    k = next((i for i in range(len(RELATIONS)) if m.group(f"k{i}")), None)
    kind = RELATIONS[k][0] if k is not None else "form" if label.form else "derived"
    art.links.append(Link(kind, words(m["words"]), label.form if kind == "form" else ""))
    source = LANG.get(m["src"].strip(" ."), "")
    if kind in {"elu", "pali", "contraction"}:
        name = {"elu": "Elu form of", "pali": "Pali form of", "contraction": "contraction of"}[kind]
        art.etymology.append(" ".join(filter(None, [name, source, roman(m["words"])])))


def parse_article(head: str, body: str) -> Article:
    head, parts = parts_of(head)
    art = Article(etymology=parts)
    text = flatten(body)
    heads = split_heads(head)
    if re.search(r"\bE[.,]? ?S\b[.,]?|\bE\. ?s\.?$", text):
        art.from_es = True
        text = re.sub(r"[\s,;.]*(?:\band\s+)?(?:\bE[.,]? ?S\b[.,]?|\bE\. ?s\.?$)", "", text)
    m = re.search(r"[\s,;.]*(?:[Ss]ee\s+)?(?:‹B[oe]t\.?›|\bBot\.)\s*(?=$|\[)", text)  # also in the botanical list
    if m:
        text = text[:m.start()] + text[m.end():]
        if not re.search("[a-z]{3}|⟦", re.sub(r"‹[^›]*›|&c", "", text)):
            art.refs.append(heads[0])
    # "කදලි , (⟦ලී⟧), ‹n.›": another ending of the headword
    m = re.match(r"^[\s,]*\(⟦([^⟧\s,]{1,6})⟧\)\s*[,.]?\s*", text)
    if m and len(AKSHARA.findall(m[1])) <= 2 and not re.match(r"[a-z]", text[m.end():]):
        heads.append(other_ending(heads[-1], m[1]))
        text = text[m.end():]
    if re.match(r"^[\s,;:.]*&c\.?(?=[\s,;:.]|$)", text):
        art.flags.append("&c. after the headword")
        text = re.sub(r"^[\s,;:.]*&c\.?(?=[\s,;:.]|$)", "", text)
    m = PLAIN_LABEL.match(text)
    if m:
        text = f"‹{m[1].strip()}›" + text[m.end():]
    art.heads = [Head(h) for h in heads]
    labels: list[Label] = []
    origins: list[str] = []
    while True:
        mark = re.match(r"[\s,;:.]*", text)[0]
        text = re.sub(r"^[\s,;:.]+(?:&c\.\s*(?==))?", "", text)
        more = re.match(r"(?:and|or|of|&)\s+(?=(?:P|T|D|Eng|Port|Sans)\b\.?,|R\. C\.)", text) if origins else None
        if more:
            text = text[more.end():]
        lead = re.match(r"(?:or\.?|and|&|also)\s*(?=[‹⟦])", text)
        rest = text[lead.end():] if lead else text
        if labels and (art.links or art.refs or ";" in mark) and OTHER_FORM.match(rest):
            break  # "v. t. See ⟦X⟧; pret. ⟦Y⟧": the label of another form
        if rest.startswith("‹"):
            k = rest.index("›")
            lab = read_label(rest[1:k])
            if lab and labels and art.links and "noun" in labels[-1].tags and "verb" in lab.tags:
                text = rest[k + 1:]  # "v. n. of ⟦X⟧, v. i.": the label of the verb
                continue
            if lab is None or (lead and labels and labels[-1].lead and not lab.lead):
                break
            if labels:
                merge(labels[-1], lab)
            else:
                labels.append(lab)
            text = rest[k + 1:]
            continue
        m = re.match(r"((?:(?:gen|acc|dat|abl|loc|voc|nom|pl|sg|pres|pret|imp|fem|emp|hon|poe|v|n|p)\.\s*)+)(?:case\s+)?(?=(?:of|for)\b)", rest)
        lab = read_label(m[1]) if m and labels else None
        if lab is not None:
            merge(labels[-1], lab)
            text = rest[m.end():]
            continue
        m = re.match(r"((?:hon|poe|obs|vul|res|inter|indef)\.)\s*(?=[(,;a-z‹⟦])(?!of\b|for\b)", rest)
        lab = read_label(m[1]) if m and labels else None
        if lab is not None:
            merge(labels[-1], lab)
            text = rest[m.end():]
            continue
        m = re.match(r"⟦([^⟧]*)⟧\s*[,.;:]*\s*(?:or\s+)?‹([^›]*)›", rest)
        if m and labels:
            lab = read_label(m[2])
            if lab is not None and lab.word_class and not lab.lead:
                labels.append(lab)
                art.heads += [Head(h, list(lab.tags)) for h in split_heads(m[1])]
                text = rest[m.end():]
                continue
        if text.startswith("("):
            end = matching(text, 0)
            if end < 0:
                m = OPEN_ANALYSIS.match(text)
                if not m:
                    break
                art.etymology.append(analysis(m[0][1:]))
                text = text[m.end():]
                continue
            content = text[1:end].strip(" .,;")
            after = text[end + 1:]
            m = re.fullmatch(rf"\s*({S})\s*(?:\.{{3,}}|…)\s*", text[1:end])
            if m:  # "(⟦කිරි⟧...) to milk": the word it goes with
                art.notes.append("with " + roman(m[1]))
                text = after
                continue
            m = re.fullmatch(r"[‹\s]*((?:with\s+)?(?:dat|acc|gen|loc)\.?)[›\s.]*", content)
            if m:
                art.paradigm.append(("with " + m[1].removeprefix("with ").rstrip(".") + ".", ""))
                text = after
                continue
            m = re.fullmatch(rf"(?:[Ss]ee(?:\s+also|\s+under)?)\s*({SLIST})\s*(?:&c\.?)?", content)
            if m:
                art.refs += words(m[1])
                text = after
                continue
            m = re.match(r"‹([^›]*)›\s*(?=of\b)", content)
            lab = read_label(m[1]) if m else None
            if lab is not None:
                content = content[m.end():]
            m = LINK.match(content)
            if m and (not (m["of"] or "").lower().startswith("fr")) and (m.end() == len(content) or lab is not None or m["of"]):
                relation(m, art, lab or (labels[-1] if labels else Label()))
                text = after
                continue
            m = re.match(r"(?:fr\.?\s+)?(T|Port|Sans|D|Eng|P|E|Hindi)\b\.?\s*(?=[,;⟦]|for [A-Z]|$)", content)
            if m or ANALYTIC.match(content):
                if not (m and re.fullmatch(r"(?:fr\.?\s+)?(?:T|Port|Sans|D|Eng|P|E|Hindi)\.?", content)):
                    art.etymology.append(analysis(text[1:end]))
                if m and m[1] != "E" and not origins:
                    origins.append(LANG[m[1]])
                text = after
                continue
            break
        m = LINK.match(text)
        if m and (m["of"] or "").lower().startswith("fr"):
            e = re.match(r"\s*(?!&)([^:;,.⟦]*)(?=[:;,.]|$)", text[m.end():])
            stop = m.end() + (e.end() if e else 0)
            art.links.append(Link("from", words(m["words"])))
            art.etymology.append(re.sub(r",? ‘?which(?: latter)? see’?$", "", analysis(text[:stop])))
            text = text[stop:]
            continue
        if m:
            relation(m, art, labels[-1] if labels else Label())
            text = text[m.end():]
            continue
        m = ORIGIN.match(text)
        if m and re.fullmatch(r"[\s.,;]*", text[m.end():]) and m[2]:
            break  # "Dutch." is the meaning
        if m:
            language = LANG[m[1] or m[2]]
            if language != "Sinhalese" and (more or not origins):
                origins.append(language)
            text = text[m.end():]
            m = re.match(rf"\s*({S})\s*(?:=\s*Sans\.?\s*({S})\s*)?(?=[,;:.‹]|$)", text)
            if m:
                art.links.append(Link("from", words(m[2] or m[1])))
                art.etymology.append(f"{origins[0] if origins else 'Sinhalese'} {roman(m[1])}" + (f" = Sanskrit {roman(m[2])}" if m[2] else ""))
                text = text[m.end():]
            continue
        break
    # "⟦X⟧ meaning), gloss": DSAL lost the opening bracket
    if re.match(r"^⟦[^⟧]*⟧[^()]*\)", text):
        end = text.index(")")
        art.etymology.append(analysis(text[:end]))
        text = text[end + 1:]
    label = labels[0] if labels else Label()
    art.tags = list(label.tags)
    origins = [label.origin] if label.origin else origins
    gloss = main_gloss(text, art)
    # "n. ap. of Vishnu", "int. of surprise", "suf., as …"
    if m := re.match(r"(of) |(?:as|used|added|affixed|signifying|denoting|expressing|expressive|giving)\b", gloss):
        kind = {"interj": "interjection", "suffix": "suffix", "prefix": "prefix", "affix": "affix", "part": "particle"}
        kind = label.name or next((kind[t] for t in art.tags if t in kind), "")
        gloss = f"{kind}{' ' if m[1] else ', '}{gloss}" if kind else gloss
    if re.fullmatch(r"\([^()]*\)", gloss) and (art.refs or art.links):
        art.notes.append(gloss[1:-1])
        gloss = ""
    lead = list(dict.fromkeys(x for g in labels for x in g.lead))
    subjects = list(dict.fromkeys(x for g in labels for x in g.subjects))
    if lead and gloss:
        gloss = " and ".join(lead) + " " + gloss
    if subjects and gloss:
        gloss = "(" + ", ".join(subjects) + ") " + gloss
    art.gloss = gloss
    art.flags += [f"origin:{x}" for x in dict.fromkeys(origins) if x != "Elu"]
    art.equivalents = list(dict.fromkeys(art.equivalents))
    return art


FAMILY = re.compile(r"\s*\(?‹(?P<f>[A-Z][A-Za-zœæ]+)\.?›[.\s]*\)?\.?|(?<=[a-z])\s*\((?!Sans)(?P<g>[A-Z][a-zœæ]{2,})\.?\)\.?")


def parse_plant(head: str, body: str) -> Article:
    """One entry of the APPENDIX, "Botanical names" (DSAL pages 734–806): always a noun."""
    text = flatten(body)
    families = [m["f"] or m["g"] for m in FAMILY.finditer(text)]
    text = FAMILY.sub(lambda m: "." if re.match(r"\s+[A-Z][a-z]", text[m.end():]) else "", text)
    text = re.sub(r"\(\s*⟦([^⟧]*)⟧\s*,\s*(?:‹adj\.?›\s*)?prefix\s*[,:]", r"(⟦\1⟧, prefix,", text)
    text = re.sub(r"\bvars?\.", lambda m: "variety" if m[0] == "var." else "varieties", text).replace("— ‹A.›", "— A.")
    text = re.sub(r"\bsp\.(?=\s*(?:;|are\b|and a\b|but\b))", "species", text)  # elsewhere "specially"
    head, parts = parts_of(head)
    art = Article(heads=[Head(h) for h in split_heads(head)], tags=["noun"], etymology=parts)
    if re.search(r"\bG\. ?D\b", text):  # "see G. D.": the General Dictionary, his main part
        art.links.append(Link("main part", [art.heads[0].text]))
        text = re.sub(r"\bsee G\. ?D\.? and(?=\s*⟦)", "see", text)
        text = re.sub(r"[\s,;.]*(?:\b(?:see|and|also)\s+)?G\. ?D\b\.?", "", text)
    m = re.match(r"^[\s,;:.]*(T|D|Port|P|Eng|Sans)[.,]+\s*(?!of\b)(?=[a-z⟦])", text)
    if m:
        art.flags.append("origin:" + LANG[m[1]])
        text = text[m.end():]
    m = LINK.match(re.sub(r"^[\s,;:.]+", "", text))
    if m and not re.match(r"[\s,;:.]*see\b", text, re.I):
        text = re.sub(r"^[\s,;:.]+", "", text)
        if (m["of"] or "").lower().startswith("fr"):
            e = re.match(r"\s*(?!&)([^:;,.⟦]*)(?=[:;,.]|$)", text[m.end():])
            art.etymology.append(analysis(text[:m.end() + (e.end() if e else 0)]))
            art.links.append(Link("from", words(m["words"])))
            text = text[m.end() + (e.end() if e else 0):]
        else:
            relation(m, art, Label())
            text = text[m.end():]
    # the bracketed account of the first member stands at the end
    for m in reversed(list(re.finditer(r"\(", text))):
        end = matching(text, m.start())
        content = text[m.start() + 1:end] if end > 0 else ""
        if re.match(rf"\s*{S}\s*(?:,|[a-z‘\"“])", content) and re.search("[a-z]{3}", content):
            art.etymology.insert(0, analysis(content))
            text = text[:m.start()] + text[end + 1:]
    m = re.match(r"^[\s,;:.]*‹(lit)\.?›\.?\s*", text)
    if m:
        text = "lit. " + text[m.end():]
    art.gloss = main_gloss(text, art)
    if re.fullmatch(r"\([^()]*\)", art.gloss) and art.refs:
        art.notes.append(art.gloss[1:-1])
        art.gloss = ""
    art.tags = ["noun"]
    art.equivalents = list(dict.fromkeys(art.equivalents))
    art.families = families
    return art
