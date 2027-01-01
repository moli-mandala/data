"""Read the etymologies that McGregor prints in square brackets."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LANGUAGE = {
    "S.": "Sanskrit", "S": "Sanskrit", "Skt.": "Sanskrit", "P.": "Persian", "A.": "Arabic", "Ar.": "Arabic", "T.": "Turkic", "Engl.": "English",
    "Eng.": "English", "Pt.": "Portuguese", "Fr.": "French", "F.": "French", "L.": "Latin", "Gk.": "Greek", "Germ.": "German", "It.": "Italian",
    "Panj.": "Panjabi", "B.": "Bengali", "G.": "Gujarati", "M.": "Marathi", "Raj.": "Rajasthani", "Tam.": "Tamil", "Kan.": "Kannada", "Tel.": "Telugu",
    "Drav.": "Dravidian", "Austro-as.": "Austroasiatic", "Austro.-as.": "Austroasiatic", "Ir.": "Iranian", "Ind.": "Indonesian", "Chinese": "Chinese",
    "Pers.": "Persian", "H.": "Hindi", "H": "Hindi", "E.H.": "Old Hindi", "Brbh.": "Braj", "Av.": "Awadhi", "KhB.": "Khari Boli", "U.": "Urdu",
    "Pk.": "Prakrit", "Pk": "Prakrit", "Pkt.": "Prakrit", "Pa.": "Pali", "Ap.": "Apabhraṁśa", "MIA": "Middle Indo-Aryan", "OIA": "Old Indo-Aryan",
    "NIA": "New Indo-Aryan", "Bihar.": "Bihari",
}
ITEM = re.compile(r"""
    (?P<sup><sp>\s*(?P<n>[^<]*?)\s*</sp>)
  | (?P<star>\*)
  | (?P<form><i>(?P<f>.*?)</i>)
  | (?P<deva><deva>(?P<d>.*?)</deva>)
  | (?P<gloss>['"‘“][^'"’”]{1,60}['"’”])
  | (?P<lang>(?:Austro-as\.|Austro\.-as\.|E\.H\.|Skt\.|Pers\.|Panj\.|Engl\.|Germ\.|Brbh\.|Drav\.|Bihar\.|Pkt\.|Raj\.|Tam\.|Kan\.|Tel\.|KhB\.|Eng\.|Ind\.|Chinese\b|MIA\b|OIA\b|NIA\b|Pk\.?|Pa\.|Ap\.|Av\.|Ar\.|Ir\.|It\.|Pt\.|Fr\.|Gk\.|[SPATHBGMLFU]\.|[SH](?=\s|$|:|;)))
  | (?P<how>cf\.?|conn\.|ad\.|f\.|w\.r\.|corr\.|incorr\.|onom\.|redupl\.|metath\.|anal\.|infld\.\s+by|reformed\s+with|dimin\.|aphet\.|w\.|for\b|by\b|with\b|via\b)
  | (?P<sign>\?\?|\?|←|→|×|\+|=|<|>|˚|°|:|;|,|\(|\)|/|&|\bor\b|\band\b|\balso\b)
  | (?P<word>[^\s<;:,()?]+)
  | (?P<space>\s+)
""", re.X | re.S)


@dataclass
class Etymon:
    form: str
    star: bool = False
    hom: str = ""
    language: str = ""                                # "" = Old Indo-Aryan
    how: str = ""                                     # "", cf., conn., ad., f., +, ×, ←
    doubt: int = 0
    clause: int = 0                                   # 0 = the first proposal, then those after ; or "or"
    gloss: str = ""


@dataclass
class Origin:
    text: str
    donors: list[str] = field(default_factory=list)   # languages named without a word: "S.", "← Drav."
    etyma: list[Etymon] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)  # onom., redupl., metath.
    unread: list[str] = field(default_factory=list)


def lift(text: str) -> str:
    """Raised numbers stand outside the italics: ‹<i>vaṭa-<sp>1</sp></i>›."""
    text = re.sub(r"<i>([^<]*)(<sp>[^<]*</sp>)([^<]*)</i>", r"<i>\1</i>\2<i>\3</i>", text)
    return text.replace("<i></i>", "")


def tokens(text: str) -> list[tuple[str, str]]:
    text = lift(text)
    out, pos = [], 0
    while pos < len(text):
        m = ITEM.match(text, pos)
        if not m:
            out.append(("odd", text[pos]))
            pos += 1
            continue
        pos = m.end()
        kind = m.lastgroup if m.lastgroup not in ("n", "f", "d") else {"n": "sup", "f": "form", "d": "deva"}[m.lastgroup]
        for k in ("sup", "star", "form", "deva", "gloss", "lang", "how", "sign", "word", "space"):
            if m.group(k) is not None:
                kind = k
                break
        value = {"sup": m["n"], "form": m["f"], "deva": m["d"]}.get(kind, m.group())
        if kind != "space":
            out.append((kind, re.sub(r"\s+", " ", value).strip()))
    return out


def read(text: str) -> Origin:
    out, language, how, star, hom, doubt, clause = Origin(text), "", "", False, "", 0, 0
    items = tokens(text)
    open_language = ""
    for k, (kind, value) in enumerate(items):
        after = items[k + 1] if k + 1 < len(items) else ("", "")
        if kind == "lang":
            if open_language and not any(x.language == open_language for x in out.etyma[-1:]):
                out.donors.append(("←" if how == "←" else "") + open_language)
            language = open_language = LANGUAGE[value]
        elif kind == "star":
            star = True
        elif (kind, value) == ("sup", "*"):                 # a raised asterisk, 20 times
            star = True
        elif kind == "sup":
            if out.etyma and items[k - 1][0] == "form" and after[0] != "form":
                out.etyma[-1].hom = value                   # Turner's number stands after the word
            else:
                hom = value                                 # McGregor's own stands before it
        elif kind in ("form", "deva"):
            for part in re.split(r"\s*,\s*", value):
                if not part:
                    continue
                st = star or part.startswith("*")
                out.etyma.append(Etymon(part.lstrip("*").strip(), st, hom, language, how, doubt, clause))
                star, hom = False, ""
            open_language = ""
            if after[1] not in (",", "and", "&", "/", "or") and after[0] not in ("sup",):
                how = how if after[0] == "form" else ""
        elif kind == "gloss":
            if out.etyma:
                out.etyma[-1].gloss = value.strip("'\"‘’“”")
        elif kind == "how":
            how = value.replace("cf", "cf.").replace("..", ".") if value.startswith("cf") else value
            if value in ("onom.", "redupl.", "metath.", "corr.", "incorr.", "dimin.", "aphet.", "w.r."):
                out.remarks.append(value)
        elif kind == "sign":
            if value in ("?", "??"):
                doubt = len(value)
            elif value in ("←", "→", "×", "+", "=", "<", ">", "˚", "°"):
                how = value
            elif value == ";" or value == "or":
                clause += 1
                if open_language:
                    out.donors.append(open_language)
                language = open_language = ""
                how, doubt = "", 0
            elif value == ":":
                if open_language:                           # ‹A.: pl. of <i>vaqt</i>›: the word after the colon is Arabic too
                    out.donors.append(open_language)
                else:
                    language = ""
                open_language, how = "", ""
        elif kind in ("word", "odd"):
            out.unread.append(value)
    if open_language:
        out.donors.append(("←" if how == "←" else "") + open_language)
    return out
