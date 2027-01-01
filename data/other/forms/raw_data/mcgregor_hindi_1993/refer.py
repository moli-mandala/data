"""What McGregor's cross-references name: ‹= घाघरा, 2.›, ‹id.›, ‹= ~ करना›, ‹see s.v.›."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUMBERS = r"\d+\.?(?:\s*[,-]\s*\d+\.?)*"
TARGET = rf"(?:(?P<sup>[¹²³⁴⁵⁶⁷⁸⁹\s]*)\s*(?P<ring>[˚°])?\s*(?P<tilde>~)?\s*(?:\{{(?P<deva>[^}}]*)\}}(?:\s*(?P<tilde2>~))?(?P<ring2>[˚°])?)?(?P<word>next|prec\b\.?|id\b\.?)?)(?:\s*,?\s*(?:esp\. )?(?:senses? )?(?P<numbers>{NUMBERS})\s*(?:\((?P<part>[a-e])\))?)?"
ONE = re.compile(rf"\s*{TARGET}\s*(?:,?\s*\(?(?:adj|adv|abs|m|f|v\.\s?[it]|inf)\.?\)?)?\s*(?:\(\{{(?P<ruled>[^}}]*)\}}(?:, \{{[^}}]*\}})*\))?\s*$")
LEAD = re.compile(r"\s*(?P<also>also\s+|usu\.\s+|(?:var|reg|corr|metath)\.\s*(?:or (?:var|reg)\.\s*)?|\?\s*)?(?P<sign>=|see also\b|see hww?\.|see s\.v\.|see\b|cf\.)?\s*(?P<rest>.*?)\s*(?:[,:]?\s*\(?\s*(?:see\s+)?s\.v\.\s*(?P<sv>[¹²³⁴⁵⁶⁷⁸⁹\s]*\{[^}]*\})?\)?)?\s*[.:]?\s*$", re.S)
ASIDE = re.compile(r"\s*,?\s*(?:q\.v\.|\((?P<said>[^()]*[a-z][^()]*)\)|and cf\. [^;]*)\s*[.]?\s*$")       # ‹= X, q.v.›, ‹= X (see also Y)›, ‹= X (the correct form)›
DOUBT = re.compile(r"\s*\(\?\)|\s*[.,]\s*\?\s*$")                                                    # ‹= X (?)›, ‹= X. ?›
RAISED = "¹²³⁴⁵⁶⁷⁸⁹ "
DIGIT = {c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")}


@dataclass
class Target:
    kind: str                                         # word, head (~), phrase (~ + word), ring (˚ + word), next, prec, id
    deva: str = ""
    hom: str = ""
    numbers: list[int] = field(default_factory=list)
    part: str = ""                                    # ‹= ईद, 2(b)›


@dataclass
class Reference:
    sign: str                                         # =, see, cf.
    targets: list[Target]
    how: str = ""                                     # also, var., reg.
    under: str = ""                                   # the word in whose article the target stands: ‹see s.v. X›, ‹= Y, s.v. X›
    doubt: bool = False
    said: str = ""                                    # what he adds about the word: ‹(esp. as tightly worn)›


def marks(markup: str) -> str:
    """DSAL's markup in short signs: a raised number as ², Devanagari in braces."""
    s = re.sub(r"<sp>\s*([\d\s]+?)\s*</sp>", lambda m: "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] for c in m[1] if c.isdigit()), markup)
    s = re.sub(r"<deva>\s*(.*?)\s*</deva>", r"{\1}", s)
    return re.sub(r"\bsee\. s\.v\.", "see s.v.", re.sub(r"\s+", " ", re.sub(r"</?(?:i|sp|span|shw)[^>]*>", "", s)).strip())


def numbers(text: str | None) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", (text or "").replace(".", "")):
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part.strip())
        if m:
            out += range(int(m[1]), int(m[2]) + 1)
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def split_targets(text: str) -> list[str]:
    """‹{X}, 1, 2, {Y}› into ‹{X}, 1, 2› and ‹{Y}›."""
    return [x.strip() for x in re.split(r"\s*(?:,\s*(?:and|or)\b|,|\bor\b|\band\b|&)\s*(?=[¹²³⁴⁵⁶⁷⁸⁹]*\s*[˚°~]?\s*\{|~|[˚°]|next|prec\b|id\b)", text) if x.strip()]


def plain(text: str) -> str:
    """Each target in braces of its own, the "~" outside: ‹{टठिया, थाली}›, ‹{~ पाताल एक करना}›, ‹{सुखी.}›."""
    def one(m: re.Match) -> str:
        words = [w.strip(" .:") for w in m[1].split(",")]
        return ", ".join(f"~ {{{w.strip('~ ')}}}" if w.startswith("~") else f"{{{w}}}" for w in words if w)
    return re.sub(r"\} ~ \{", " ~ ", re.sub(r"\{([^}]*)\}", one, re.sub(r"(?<![^\s=])-\{", "{-", text)))


def read(text: str) -> Reference | None:
    """The reference if ``text`` is nothing else, otherwise None."""
    text = re.sub(r"\} \{", " ", plain(text)).replace("}:-", "}").replace("}/", "}").replace("s.vv.", "s.v.")
    text, doubts = DOUBT.subn("", re.sub(r",? or \(\?\) \{[^}]*\}", "", text))
    r = simple(text)
    if r is None and re.match(r"\s*(?:=|see\b)", text) and (aside := ASIDE.search(text)):       # ‹= काछ (esp. as tightly worn)›
        r, said = simple(text[:aside.start()]), aside["said"] or ""
        if r:
            r.said = "" if re.match(r"(?:see|cf\.|and|q\.v\.|s\.v\.)\s|the correct form", said) else said
    if r:
        r.doubt = bool(doubts)
    return r


def simple(text: str) -> Reference | None:
    m = LEAD.match(text)
    if not m or not m["rest"] and not m["sv"] and not re.search(r"s\.v\.|hww?\.", text):
        return None
    if not m["sign"] and not re.match(r"(?:id|prec)\b", m["rest"]):        # a bare "next" is an English word
        return None
    sign = {"=": "=", None: "="}.get(m["sign"], "cf." if m["sign"] == "cf." else "see")
    under = re.sub(r"[{}\s]", "", m["sv"] or "")
    if m["sign"] == "see s.v." and re.fullmatch(r"[¹²³⁴⁵⁶⁷⁸⁹\s]*\{[^}]*\}\.?", m["rest"]):       # the word itself, in the article on another
        return Reference(sign, [], (m["also"] or "").strip(), re.sub(r"[{}\s.]", "", m["rest"]))
    targets = []
    for piece in split_targets(m["rest"]):
        if twice := re.fullmatch(rf"~\s*~(?: \{{(?P<deva>[^}}]*)\}})?(?:,? (?P<numbers>{NUMBERS}))?", piece):              # ‹= ~ ~›, ‹= ~ ~ चलना, 2›
            targets.append(Target("phrase", f"~ ~ {twice['deva'] or ''}".strip(), "", numbers(twice["numbers"])))
            continue
        t = ONE.match(piece)
        if not t or not (t["deva"] or t["tilde"] or t["word"]):
            return None
        kind = (t["word"] or "").rstrip(".")
        kind = kind or ("ring" if t["ring"] else "phrase" if (t["tilde"] or t["tilde2"]) and t["deva"] else "head" if t["tilde"] else "word")
        deva = t["deva"] or ""
        if kind == "phrase":
            deva = f"{deva} ~" if t["tilde2"] else f"~ {deva}"
        targets.append(Target(kind, deva, "".join(DIGIT[c] for c in t["sup"] if c in DIGIT), numbers(t["numbers"]), t["part"] or ""))
    if not targets and not re.search(r"s\.v\.|hww?\.", text):
        return None
    return Reference(sign, targets, (m["also"] or "").strip(), under)
