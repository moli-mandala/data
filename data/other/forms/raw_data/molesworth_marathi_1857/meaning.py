"""The short meaning of an article, and the articles that only point to another word.

Molesworth's definitions are long. ``gloss`` keeps the leading clause of each sense, joined with semicolons and at
most ``LIMIT`` characters together; it never cuts inside a word. The complete text goes to the entry-text file.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from parse import JOIN, SCRIPT, bracket, native, plain, senses

LIMIT = 80

# ------------------------------------------------------------------------------------------ references

SEE = re.compile(r"\b[Ss]ee\b|\bq\. ?v\.")
WORDS = set(
    """a above abridged abbreviation abbreviated active adjective all also an and applied approved as at below better both bridged by
    careless carelessly causal childish coarse common commoner commonest commonly compounds contemptuous contracted contraction
    contractions corr. correct correctly corrupt corrupted corruption corruptions corruptly covert derivative derived dialectic dim.
    diminutive disrespectful erroneous explained explanation familiar false for form formation formations formed forms from
    frequently full gen. generally gross ill in incorrect incorrectly inelegant inf. infra intens. intensive intended into is
    large light loose low meaning metathesis misapplied mispronunciation misspelling misspellings mistake mistaken misused miswritten
    more most name noun obsolete obs. occasionally of often on one or order ordinary original phrases plural poetic poetical poetry
    popular popularly preceding preferable preferably pronounced pronunciation proper properly provincial q. qualif. qualifying
    rather regular ridiculous rude rustic same sanskrit see sense senses similar simple softened softening sometimes sp. spelling
    spelt sportive spurious still strictly sup. supra synonymous term terms than the their this to under used usual usually v.
    variation variety verb verbal vulgar vulgarism vulgarly with word words written wrong wrongly &c. & its lighter usually,
    commonly, properly, better,""".split()
)
CUES = re.compile(
    r"\b(?:(?:see|commonly|usually|properly|better|preferably|correctly|popularly|generally|corrupt\w*|incorrect\w*|"
    r"mistake\w*|misused|miswritten|misspelling\w*|mispronunciation|abridged|bridged|abbreviat\w+|contract\w+|metathesis|"
    r"same|verbal|causal|active|for|form|forms|formation\w*|formed|vulgarism)\b|(?:corr|intens|dim|qualif)\.)", re.I
)
DERIVED = re.compile(r"\b(?:intens\.|intensive|dim\.|diminutive|verbal|causal|qualif\.|qualifying|contemptuous|active)", re.I)
TAIL = re.compile(
    r"(?:\s*(?:[SCRW]\b(?! [A-Z][a-z])|&c\.|q\. ?v\.|supra|infra|above|below|\(S\)|\([^()]{0,40}\)|_[a-z ]+_|"
    r"(?:,\s*)?(?:&|and)\s+(?:its\s+|their\s+)?(?:compounds|derivatives|phrases|others)|"
    r"(?:in|under)\s+(?:its\s+|the\s+)?(?:first|second|third|fourth|fifth|last|1st|2nd|3rd|[4-9]th|other|similar|figurative)[^.«]{0,40}?"
    r"(?:senses?|sig\w*\.?|division\w*)|(?:esp\.\s+)?(?:in\s+|under\s+)?[Ss]ig\.?\s*[IVX]+\b(?:\s*(?:&|and|,|or)\s*[IVX]+\b)*|[,;:.]))*"
)


@dataclass
class Reference:
    kind: str                                        # "see", "form" or "derived"
    targets: list[str] = field(default_factory=list)
    words: str = ""                                  # as printed
    rest: str = ""                                   # what the article says after it
    neighbour: str = ""                              # "preceding", "precedings", "following": the article is not named


UNDER = re.compile(
    r"[^()]{0,190}?(?:\b[Ss]ee\b(?:[^«».]|«[^»]*»){0,60}?\bunder\b[^«.]{0,60}?|\b(?:better|correctly|commonly|preferably)\s+(?:written|spelt)\s+(?:with\s+|under\s+)?)"
    rf"({SCRIPT}(?:{JOIN}{SCRIPT})*)"
)
NEIGHBOUR = re.compile(
    r"^(?:(?:The )?same with the word (?:preceding|following)|(?:See|Same as|Dim\. of|Intens\. of|A form of|A variation of)\s+(?:in order\s+)?the\s+(?:\w+\s+)?(?:preceding|following)\b[^.«]{0,60}?words?|"
    r"(?:See|Same as)\s+the\s+(?:\w+\s+)?words?\s+(?:preceding|following)|(?:See|Same as)\s+the\s+(?:preceding|following|next)\b)"
    r"[^.«]{0,80}?\.?(?=\s*\d|\s*[A-Z]|\s*$|\s*«)"
)
POINTER = re.compile(                                 # "For this word … see «X»", "Usually «X», which see in the second sense"
    rf"(?:(?:For |Of )?[Tt]his word\b[^«.]{{0,90}}?\bsee\b[^«.]{{0,50}}?({SCRIPT})|"
    rf"(?:[CRWP] )?(?:Usually|Commonly|Or|From|Used in poetry for|This agrees well with the word)\s+({SCRIPT}(?:{JOIN}{SCRIPT})*)(?:\s*&c\.)?,?\s+"
    r"(?:which(?: forms?)?(?: therefore)?|under which)\s+see\b[^«.]*)\.?"
)
LISTED = re.compile(r"^[\s.,]*(?:and numerous others|More commonly written with «|with «[^»]*» See\b|and other compounds|See (?:this|these|all)\b|For\s+(?:words|these|compounds|other)|These|Of these|This form|A (?:common|vitious)|All\b)")


REMARK = re.compile(                                  # after a reference: a word on spelling or use, not a definition
    r"(?:_[^_]*_\s*)*(?:$|[&?-]|«|(?:as also|excepting|except in)\b|(?:And|Both|[Ss]ee|Note|As|This|Also|For «|Under|Because|The (?:learner|correct)|In the (?:following|Desh)|"
    r"[IVX]+\.|\((?:From|The)|Ex\.|Pr\.)(?:\W|$)|(?:(?:And|and|For) )?«)"
)


CITED = rf"({SCRIPT}(?:{JOIN}{SCRIPT})*)"
SENTENCES = [re.compile("^" + p) for p in (           # an article that only says where the word is really to be found
    rf"Derived and applied as {CITED}",
    rf"(?:This|These)\b[^«]{{0,110}}\b(?:common|popular)\s+(?:as|than)\b[^«]{{0,20}}{CITED}",
    rf"(?:This|These)\b[^«]{{0,170}}\b(?:should be|(?:better|commonly) written|mis-?spellings? of|misspelled words|corruptions? of|way of spelling|form of writing\.)\s+{CITED}",
    rf"(?:This word and its|These words being|This form of|This is the|These words are|This word, being)\b.{{0,240}}?\b(?:commonly written|[Ss]ee|See the correct form)\s+{CITED}",
    rf"[^«]{{0,20}}\boccurs only in poetry, and there under the form {CITED}",
    rf"(?:and other compounds )?may be learned from {CITED}",
    rf"This word as well as {CITED} \(which see",
    rf"Barbarous misspellings? of {CITED}",
    rf"Also, sometimes, «[^»]*» & «[^»]*»\. See {CITED}",
)]
REDUP = re.compile(
    r"^(?:From («[^»]*») by redup\.(?:, and used for it[^.]*\.)?|Formed by redup\. from («[^»]*»)|(«[^»]*») by redup\.)[\s,]*(?:q\. ?v\.\s*)?(?:Sig\. [IVX]+\.\s*)?"
)


def _words(cited: str) -> list[str]:
    found = [native(p).strip("॰ ") for t in re.findall(r"«([^»]*)»", cited) for p in re.split(r"[,.]", t)]
    return [t for t in dict.fromkeys(found) if t]


def reference(body: str) -> Reference | None:
    """``See «X»``, ``Commonly «X»``, ``Vulgar for «X»`` … at the start of a body.

    A list of words may say it in a sentence: ``For words beginning with «अइ» and «अई», see under «ऐ»``.
    """
    if LISTED.match(body):
        m = UNDER.match(body)
        if m:
            return Reference("see", _words(m.group(1)), plain(body[:m.end()]), "")
    for pattern in SENTENCES:
        m = pattern.match(body)
        if m:
            rest = re.sub(r"^\s*(?:&c\.|q\. ?v\.)?[\s.,]*", "", body[m.end():])
            return Reference("form", _words(m.group(1)), plain(m.group(0)), rest if re.match(r"\d", rest) else "")
    m = REDUP.match(body)
    if m and not body[m.end():] and not m.group(3):
        return Reference("derived", _words(m.group(1) or m.group(2)), plain(body))
    m = POINTER.match(body)
    if m:
        rest = body[m.end():].strip()
        return Reference("see" if m.group(1) else "form", _words(m.group(1) or m.group(2)), plain(m.group(0)), rest if re.match(r"\d", rest) else "")
    m = NEIGHBOUR.match(body)
    if m:
        where = "following" if re.search(r"following|next", m.group(0)) else "preceding"
        kind = "derived" if re.match(r"(?:Dim|Intens|Verbal)", body) else "see"
        rest = body[m.end():].strip(" .,;")
        return Reference(kind, [], plain(m.group(0)), rest if re.match(r"\d", rest) else "", where + ("s" if "words" in m.group(0) else ""))
    m = re.match(rf"((?:See\b[^«‹()]{{0,75}}|[^«‹()]{{0,75}}?))\s*({SCRIPT}(?:{JOIN}{SCRIPT})*)", body)
    if not m:
        return None
    lead = m.group(1)
    if re.search(r"[.;:!?] [A-Z]", lead) or not CUES.search(lead):
        return None
    words = re.findall(r"[A-Za-z&]+\.?(?:c\.)?", lead.replace("_", ""))
    if not re.match(r"See\b", lead) and any(w.lower() not in WORDS and w.lower().rstrip(".") not in WORDS for w in words):
        return None
    after = body[m.end():]
    tail = TAIL.match(after)
    rest = after[tail.end():].strip()
    kind = "derived" if DERIVED.search(lead) else ("see" if SEE.search(lead) else "form")
    if rest and re.match(r"[a-z]", rest) and not re.match(r"(?:see|also|as also|excepting|except in)\b", rest):
        if kind != "see":
            return None                              # "A form of «X» used in …" is a definition
        first = END.search(rest)
        rest = rest[first.end():].strip() if first else ""
    if REMARK.match(rest):
        rest = ""
    return Reference(kind, _words(m.group(2)), plain(body[:m.end()] + after[:tail.end()]), rest)


# ----------------------------------------------------------------------------------------------- gloss

ABBREVIATIONS = r"(?:i\. e|e\. g|viz|esp|gen|fig|lit|opp|disting|contrad|corr|Imit|imit|comp|con|neg|ex|sc|vid|cf|obs|Mr|Dr|St|No|no|inv|g)"
END = re.compile(
    r"(?<!\bi)(?<!\be)(?<!\bg)(?<!\bo)(?<!\bs)(?<!\bq)(?<!\bviz)(?<!\b[Ee]sp)(?<!\b[Gg]en)(?<!\bfig)(?<!\blit)(?<!\b[Oo]pp)(?<!\b[Dd]isting)"
    r"(?<!\b[Cc]ontrad)(?<!\b[Cc]orr)(?<!\b[Ii]mit)(?<!\bcomp)(?<!\bcon)(?<!\bneg)(?<!\bMr)(?<!\bDr)(?<!\bSt)(?<!\bNo)(?<!\bsc)"
    r"(?<!\battrib)(?<!\b[Cc]orrel)(?<!\b[Ii]ntens)(?<!\b[Dd]im)(?<!\b[A-Z])(?:\.|[!?](?!\s+[a-z]))(?=\s|$|[)\"]|_ +[A-Z«])"     # nor "F. nitida"
)
STOP = re.compile(r"\s*(?:(?:[;,]\s*)?(?:\bas\s+)?«[^»]*॰[^»]*»|(?:[;,]\s*)?\bas «[^»]*»(?=\s*(?:[.;,]|$|[A-Z]))|\bEx\b\.?|\bex\. (?=«)|\bPr\b\.?|_(?:v|v c|v i|vc|vi)_|\bEx\. of|\bg\. of\b|\bin\. con|\bneg\. con|(?<=[a-z»,] )(?:Correl|Opp|Gen|Disting|Contrad)\.|\bq\. v|\bSee\b|\bGrah\b|(?<=[a-z.,;] )[Ff]or (?:«[^»]*» as|other (?:senses|meanings|significations))\b|,? (?:under |for )?which see\b)")
LEADING = re.compile(
    r"^(?:\s*\bq\. ?v\.(?: supra| infra)?,?|\s*(?:(?:also|and|or|&|as|used|a|an|in|esp\.)\s+)*_(?:s |pl |sing )?[a-z][a-z .&]{0,14}_[.,]?|\s*(?:\(S\)|S|C|R|W|P|N\. ?D\.)(?=\s)(?:\s*(?:&|and|or)\s*(?:C|R|W|P)(?=\s))*|"
    r"\s*(?:with\s+)?(?:in\.? ?con\.|neg\. ?con\.|g\. ?of ?[os]\.)|\s*(?:esp\. )?in (?:N\. ?D\.|[CRW]\b)\.?|"
    r"\s*(?:&|,|;|:|\.|—|-)(?=\s|«|\()|\s*pop\.(?=\s+(?:_|\(|[A-Z]))|\s*&c\.(?=\s+[A-Z(])|\s*(?:(?:or|also|and|&|esp\.|pop\.|with|sometimes|ironice|commonly|gen\.),?\s+)+-?«[^»]*»(?=\s*(?:_|«|or|&|[A-Z(,]))|\s*«[^»]*»(?=\s*(?:_[a-z ]+_|or «|& «|, «)))"
)
SMALL = {"a", "an", "the", "of", "or", "and", "to", "in", "on", "with", "by", "for", "from", "as", "at", "that", "which", "who", "is", "are",
         "be", "its", "his", "her", "their", "any", "some", "into", "upon", "not", "no", "when", "where", "whether", "so", "such", "one's",
         "this", "these", "than", "if", "whose", "&", "was", "were", "been", "has", "have", "having", "being", "it", "he", "she", "one", "esp."}
BREAK = re.compile(
    r"\s+(?=(?:that|which|who|whose|whom|when|where|whether|as|so|used|worn|made|given|placed|put|considered|consisting|"
    r"having|being|in|on|with|by|for|from|upon|over|under|at|to|into|without|through|during|between|among|amongst|"
    r"and|or|but|if|because|while|of|opp\.|esp\.|i\. e\.|viz\.)\b)"
)


SPELLED_OUT = (
    (r"\bi\. ?e\b\.?", "i.e."), (r"\be\. ?g\.", "e.g."), (r"\bgen\b\.?", "generally"), (r"\besp\b\.?", "especially"),
    (r"\b(?:in )?[Oo]pp\b\.? (?=(?:both )?to\b)", "opposed "), (r"\b[Dd]isting\. (?=from)", "distinguished "),
    (r"\b(?:as |in )?[Cc]ontrad\. (?=from)", "as distinct "), (r"\b(?:as |in )?[Cc]ontrad\. (?=to)", "as opposed "),
    (r"\b[Ii]ntens\. (?=of|form)", "intensive "), (r"\b[Dd]im\. (?=of|form)", "diminutive "), (r"\b[Cc]orr\. (?=of)", "corruption "), (r"\b[Cc]orr\. (?=from)", "corrupted "),
    (r"\b[Qq]ualif\. (?=form)", "qualifying "), (r"^[Vv]erbal of", "verbal noun of"), (r"\b[Cc]orrel\. (?=with|of|to)", "correlative "),
    (r"\blit\. fig\.", "lit. and fig."),
)


NOT_NAMES = set(
    """ADDENDA Allspice Axiom BREAK Better Birch Bordered Bowls Carbine Chicken Combings Commonly Conjectural Contrariwise Factotum
    Finis Gaffer Gentian Gigantic Greased Imit Imprisoned Inoculated Intens Irrelevantly Lately Mispronounced Mistaken Moonseed
    Moveables Natives Opal Panic Pangolin Plantain Pooh Properly Prov Reciprocation Ringed Satinwood Secularity See Sheriff Sig
    Solvent Soubriquet Strangles Supreme Tag Taper Teak Teakwood Tomato Tomboy Vacillation Vinegar Yog Banana Bindweed Cress Dill
    Eggplant Elk Jasmine Oleander Hogplum Hoopoe Aloe Harnai Punisher Panic Steam Mort""".split()
)


class Names:
    """Words that Molesworth writes with a capital inside a sentence: names, castes, months, plant genera."""

    def __init__(self, bodies):
        inside, small = Counter(), Counter()
        for body in bodies:
            text = plain(re.sub(r"«[^»]*»", "×", body))
            inside.update(re.findall(r"(?<=[a-záíú,] )[A-ZÁÍÚ][\w'̤-]+", text))
            small.update(re.findall(r"\b[a-zæœáíú][\w'̤-]+", text))
        self.names = {
            w for w, n in inside.items()
            if n >= 2 and n / (n + small[w[0].lower() + w[1:]]) > 0.6 and not re.search(r"(?:ing|ingly|ness|edly)$", w)
        } - NOT_NAMES
        # "Palm-tree", "Cock's" are ordinary words, "Bráhman-boy", "Krishn̤a's" are not
        self.names = {w for w in self.names if not re.search(r"-[a-z]|'s$", w) or re.split(r"-|'s$", w)[0] in self.names}

    def lower(self, text: str) -> str:
        """The clause without the capital of its first word, unless that word is a name."""
        m = re.match(r"([\"'“(]*)([A-ZÁÍÚÆ][\w'̤-]*)", text)
        if not m or m.group(2) in self.names or re.match(r"[A-Z]{2,}|(?:I|Mrs?)\b|[A-Z]\.", text[m.start(2):]):
            return text
        at = m.start(2)
        return text[:at] + text[at].lower() + text[at + 1:]


SETTING = re.compile(
    r"^(?:(?:Chiefly|Mostly|Mainly|Only|Used|used|Esp\.|Gen\.|Commonly|Confined|chiefly|only|mostly)\s+)*(?:in|In|to)\s+"
    r"(?:the\s+)?(?:poetry|law|grammar|logic|rhetoric|music|arithmetic|algebra|geometry|medicine|astronomy|astrology|numismatics|prosody|"
    r"recent translations|astron\. tables or calculations|computations?|covert phraseology|covert speech|derision|"
    r"philosophy|architecture|anatomy|alchemy|accounts|chess|cards|computation|theology|ethics|poetry and prose|notes|books)\b[^.«]{0,25}\.\s+(?=[A-Z(])"
    r"|^(?:Poetry|Obs|Vulgar|Low|Obscene|Inelegant|Colloquial|[Ll]aw|Local)\.\s+(?=[A-Z(])"
    rf"|^(?:(?:Chiefly|Commonly|Usually|Gen\.|Mostly|Only|Esp\.)\s+)?[Uu]sed\s+(?:only\s+|chiefly\s+|esp\.\s+|gen\.\s+)?with\s+(?:the verbs?\s+)?"
    rf"{SCRIPT}(?:(?:{JOIN}|,?\s*){SCRIPT})*(?:\s*&c\.)?[\s.:,;—]*(?=[A-Z])(?!To [a-z])"
)


# a first sentence that says where or how the word is used, before the sentence that defines it
NEXT = (r"(?=(?:\(|[A-Z]))(?!\(?(?:Ex|Pr|See|Also|It|Its|This|These|They|There|Hence|Used|Applied|Held|Erected|Note|As|For|In|At|He|She|Some|Such|When|"
        r"Where|If|But|And|Or|Opp|Disting|Contrad|Correl|Imit|Intens|Dim|Corr|Grah|Commonly|Better|Properly|Esp|Gen|Compare|Comp|Cf|Sometimes|Usually|Often|Said|From|Monkeys|Only|Rarely)\b)")
SENSE_OF = re.compile(
    r"^(?:(?:[^.;]{0,40}\b)?(?:Used|used|Applied|Said)\b[^.;]{0,170}?\b(?:in the senses?(?: of)?|to signify|to express|expressive of)|"
    r"[^.;]{0,170}?\b(?:signifying|implying|expressing|meaning|denoting))[,:]?\s+(?=(?:A|An|The|To|In|On|Of) [a-z]|[A-Z][a-z]+(?:[,.;]| [a-z]))"
)
MEANS = re.compile(r"^«[^»]*» (?:_[a-z ]+_ )?(?=is\b|are\b|further|also|likewise|means|signifies|denotes)(?:is |are )?(?:(?:further|also|likewise|primarily|moreover|then|again)[, ]+)*(?:means |signifies |denotes |by eminence, )?(?=(?:A|An|The|To|One|That) [a-z])")
USE = re.compile(
    r"^(?:(?:Always|Chiefly|Mostly|Only|Commonly|Freely|Generally|Gen\.|Esp\.)\s+)?Used (?!of\b|for\b|to\b)"
    r"(?:[^.]{0,170}?(?:(?<!\bcon)(?<!\bcomp)\.\s+|_[a-z ]+_\s+)|[^.«]{0,40}\bas «[^»]*»,?\s+)" + NEXT
)
LABEL = re.compile(                                   # "Weaver's term. The woof", "A comprehensive term. Grain, pulse, and such-like"
    r"^(?:An? |The )?(?:(?!(?:of|cant|Cant|first|third|middle)\b)[\w'-]+[ -]){0,2}(?:term|word)s?(?: (?:of|in|at|among|amongst) [^.;,«]{0,30}(?:«[^»]*»)?)?\.\s+" + NEXT
)
REGISTER = re.compile(r"\s*(?:(?:A )?([Cc]ant)(?: (?:term|word))?|([Jj]ocosely|[Cc]ontemptuously|[Rr]evilingly|[Ii]ronically|[Aa]llusively|[Ff]amiliarly|"
                      r"[Hh]umorously|[Vv]ulgarly|[Cc]oncretely|[Aa]ttributively)(?: or \w+)?)\.\s+" + NEXT)
WITH_VERB = re.compile(r"^[—-]?\s*(?:(?:[Uu]sed|[Ww]ith)\b[^A-Z«]{0,60})?«([^»,.-]+णें)(?=[»,.-])[^A-Z]{0,200}?\s(To [a-z])")
BARE = re.compile(
    r"(?:used|applied|said)(?: as (?:an? )?(?:s [mfn]|s|ad|a|noun|subs|adj))?(?: also| much| adv| adverbially| as a and ad| as an? (?:noun|adj)| sometimes| constantly| subs| with| by meton| by| fig| freely| for| in)*"
    r"|with(?: [\u0900-\u097f]+)?(?: etc\.)?|especially|freely|laxly|commonly|sometimes|hence|also|note|as|fig(?:uratively)?|lit|poetically|comprehensively|corruptly|etc\.?|pop", re.I
)
GRAMMAR = re.compile(                                 # a clause that only says how the word is used
    r"(?:(?:and|also|but|sometimes|often|generally|it is|is|further|used|freely|further,) )*(?:used )?(?:as )?(?:subs|adj|ad|a|prep|s [mfn]|s)(?: and (?:prep|ad|a|subs))?"
    r"(?:$| (?:for|and|in comp|in con|with|sometimes|decl|especially)\b.*)|(?:irregular )?(?:loc|gen|acc|pl|sing)|neg|attrib|(?:(?:gen|generally|esp|especially|mostly|used)\.? )+in (?:the )?obl\b.*|(?:also,? )?by redup\.?|(?:freely |especially |mostly )?in comp\b.*|used pl|"
    r"(?:(?:and|also|sometimes|often|generally) )*used (?:pl|sing|ad|adj|subs)(?: for [\u0900-\u097f]+)?", re.I
)
NAMING = re.compile(                                  # a clause that only names the usual spelling or another word
    r"(?:(?:and|or|also|but|although|though|yet|more|most|less|much|far|not|so|as|very|with|perhaps|now) )*"
    r"(?:(?:commonly|usually|properly|preferably|better|correctly|incorrectly|accurately|inaccurately|vulgarly|generally|ordinarily|"
    r"otherwise|sometimes|often|or|and|for|also)\b,? ?)+"
    r"(?:(?:and|although|though|but|yet|less|more|better|correctly|commonly|incorrectly|inaccurately|properly|preferably|called|termed|"
    r"named|written|spelled|spelt|used|occurring|known|confounded|for|with|as|in|the|senses?|of|malady|other|figurative|applications|see|"
    r"preferable|form) ?,? ?)*[\u0900-\u097f].*"
    r"|used (?:also |sometimes )?(?:for|as) [\u0900-\u097f].*|(?:(?:as|in) )?(?:distinct|distinguished|contrasted) (?:from|with) [\u0900-\u097f].*|as opposed to [\u0900-\u097f].*", re.I
)
ABOUT = re.compile(                                   # a clause that only says where or how the word occurs
    r"(?:sometimes )?(?:it|this (?:form|word|meaning)|[\u0900-\u097f]+) (?:is (?:(?:often|sometimes|frequently|commonly|generally|also|mostly) \w+|used|little known)\b"
    r"|often|sometimes|occurs|bears|corresponds|will (?:be|sometimes)|appears)\b.*"
    r"|(?:sometimes |also )?(?:used|misused|confounded)\b[^()]*?\b(?:senses? of|interchangeably with|synonymously with|variations of|for|as|with|after|derivatives?) (?:its derivatives? )?"
    r"[\u0900-\u097f].*|used sometimes in the sense of the preceding word|used by some in corruption of .*"
    r"|(?:sometimes |also )?used(?:,? by some|,? often| also| sometimes| more especially)*(?: (?:adverbially|passively|transitively|intransitively|literally|attrib|expletively)\b.*| with numerous nouns)?", re.I
)
PLACE = re.compile(r"^(?:(?:In|At|On|Among|Amongst|Chiefly|With|Under|During|By|Of)\b|Esp\.)(?! (?:which|whom|whose)\b)[^«.]{0,110}?(?:«[^»]*»[^«.]{0,40}?){0,3}(?<!\bcomp)(?<!\be)(?<!\bg)(?<!\bi)\.\s+" + NEXT)
LAXLY = re.compile(
    r"^(?:(?:also|and|or)\s+)?(?:(?:Hence|hence|Further|Understood (?:freely )?as|Laxly|Freely|Loosely|Ironically|Commonly|Popularly|Extravagantly|Appellatively|By (?:meton|popular)\b[^.,:;]{0,25}|By extension|"
    r"laxly|freely|loosely|ironically)(?:\s*(?:&|and|or|,)\s*)?)+[.,:;]?\s+(?=[A-Z])"
)
SIG = re.compile(r"\s*(?:\b(?:esp\. |excepting |only |except )*(?:in |of |under )?)?\b[Ss]ig\.? ?[IVX]+\b\.?(?:(?:,| &| and| or) ?[IVX]+\b\.?)*")
COMPOUND = re.compile(r"^(?:Used )?[Ii]n comp\.(?: with [^.;«]{0,40}?)?[,:;]?\s+(?:as «[^»]*»[\s.,;]*)?(?=[A-Z])")
INFINITIVE = re.compile(r"(?:[.—:)»_,;]\s*)(To [a-z])")


FIELD = re.compile(r"^In (?!(?:order|short|general|fine)\b)[^.;()]{4,70}?(?:(?<!i)(?<! e)(?<!\bcomp)(?<!\bcon)\.|,)\s+(?=(?:An?|The|Such|To|[A-Z][a-z]+(?:ed|ing)?)\s)(?!(?:Ex|Pr|See|Used|Also|It|This|These)\b)")


def _strip(sense: str, kind: str = "") -> str:
    """The sense without the labels, constructions, brackets and remarks on use in front of its definition."""
    sense = re.sub(r"^\d{1,2} (?=\S)", "", sense)          # the rest of "See «X». 2 Foul, filthy"
    sense = re.sub(r"^i\. ?e\.\s+", "", FIELD.sub("", sense))
    while True:
        m = LEADING.match(sense) or (REDUP.match(sense) if REDUP.sub("", sense) else None) or SETTING.match(sense) or COMPOUND.match(sense) or SENSE_OF.match(sense) or LAXLY.match(sense) or MEANS.match(sense) or LABEL.match(sense)
        if not m and kind:                                 # "At a smithy. The wielder of the sledge": not for adverbs
            m = USE.match(sense) or PLACE.match(sense)
        if m and m.end():
            sense = sense[m.end():].lstrip()
            continue
        if sense.startswith("("):
            end = bracket(sense, 0)
            after = sense[end:].lstrip() if end else ""
            if end and after and not re.match(r"[a-z]", after):
                sense = after
                continue
            if end and after:                        # "(Possible, purposed &c.) to be known": keep its first words
                first = re.split(r",|\s&c\.|;", sense[1:end - 1])[0]
                return f"{first} {after}"
            if not end:
                sense = sense[1:]
                continue
        return sense.strip()


def _without_brackets(text: str, names: Names) -> str:
    out, i = [], 0
    while i < len(text):
        if text[i] == "(":
            end = bracket(text, i)
            after = re.match(r" ([A-Z][a-z]+)\b", text[end:]) if end and text[end - 2] == "." else None
            if after and after[1] not in names.names and re.search(r"[a-z»] $", "".join(out[-2:])):
                out[-1] = ". "                       # "To smear (vessels &c.) The common word is …"
            i = end or len(text)
            continue
        out.append(text[i])
        i += 1
    return re.sub(r"\s+([,;:.])", r"\1", re.sub(r"\s+", " ", "".join(out))).strip()


def clauses(sense: str, names: Names, kind: str = "") -> list[str]:
    """The clauses of the first sentence of one sense, cleaned: no brackets, no example, no application."""
    sense = re.sub(r"\b([Ww]ith) neg\. ?con\.(?= [A-Z])", r"\1 a negative.", SIG.sub("", sense))
    text = _strip(re.sub(r"\b([Ww]ith) neg\. ?con\.", r"\1 a negative", sense), kind)
    text = re.sub(r"^(An?|The)\. (?=[a-z])", r"\1 ", _without_brackets(text, names).replace(")", "").replace("\ufffd", ""))
    text = re.sub(r"\bgen\. (?=([A-Z][a-z]*)\b)", lambda m: m[0] if m[1] in names.names else "generally. ", text)
    text = re.sub(r"\bpat\. or mat\.", "paternal or maternal.", text)
    text = re.sub(r"\b([PpMm]at)\. (?=(?:great[- ])*(?:grand|uncle|aunt|father|mother))", r"\1ernal ", text)
    text = LAXLY.sub("", text)
    figurative = re.match(r"\s*(?:fig\.|figuratively[,.]?)\s+", text, re.I)
    if figurative:
        text = _strip(text[figurative.end():], kind)
    register = REGISTER.match(text)                        # "Jocosely. A name for the city": the label goes with the meaning
    if register:
        text = _strip(text[register.end():], kind)
    if kind == "verb" and not re.match(r"To\b", text):     # "Used only of X. To cry": a verb is defined by "To …"
        verb = INFINITIVE.search(text[:220])
        if verb:
            text = text[verb.start(1):]
    text = re.sub(r"(?:,? (?:and|&) )?(?:in|neg)\.? ?con\.(?= To )", "", text)
    text = re.sub(r"^((?:[Ii]n|[Ss]ometimes|[Oo]ften|[Gg]en\.)[^_;.]{0,14})?_[a-z ]+_ (?=[A-Z])", "", text)     # "In Konkan̤ _m_ Tobacco"
    use = WITH_VERB.match(text)                            # "Used with «पडणें», «देणें» &c. To fall upon the face"
    if use:
        text = f"with «{use.group(1).strip()}»\u2025 to{text[use.start(2) + 2:]}"
    stop = STOP.search(text)
    if stop:
        text = text[:stop.start()]
    other = re.search(r"\s*[;,:.]?\s*(«[^»]*»)(?:(?: or | & |, )-?«[^»]*»)*\s*_[a-z &]+_\.?\s+(?=[A-Z(])", text)
    if other:                                              # a further headword inside the article: "… «उंड्येल» _n_ The oil of it"
        needed = re.search(r"\b(?:of|for|to|with|called|from|the|an?)$", text[:other.start()])
        text = text[:other.start()] + (" " + re.split(r"[.,]", other.group(1).strip("»"))[0] + "»" if needed else "")
        text = re.sub(r"[\s,]+(?:or|and|&|also|commonly|sometimes)$", "", text)
    text = re.sub(r"(«[^»]*»),? ([A-Z][a-z]+)(?= )[^.;:]*", lambda m: m.group(0) if m.group(2) in names.names else m.group(1), text)
    text = re.sub(r",? and _[a-z ]+_ (?=(?:A|An|The|Its|the|its) )", "; ", text)
    text = re.sub(r"&c\b\.?", "&c\u2024", text)
    end = END.search(text)
    more = re.search(r"(?<!\bto )(?<!\bof )(?<!\bfor )(?<!\bwith )&c\u2024(?=\s+(?:[A-Z]|«))", text)
    cut = min([m.end() for m in (end, more) if m] or [len(text)])
    text = text[:cut]
    text = re.sub(r"\s*,\s*—\s*", ", ", text)         # "a Miser,—one who guards": a continuation, not an application
    dash = re.search(r"\s*[;:.]?\s*—", text)
    if dash and re.search(r"\w{2}", text[:dash.start()]):
        text = text[:dash.start()]
    out = []
    for part in re.split(r"\s*[;:]\s*", text):
        part = plain(_strip(part) if out else part).replace("&c\u2024", "etc.").replace(" & ", " and ")
        part = re.sub(r"^(?:also|and|or|hence|but|thus|and hence|and thus|as(?! (?:it were|if|far|long|much|soon|well)\b))\b[, ]*", "", part, flags=re.I) if out else part
        part = re.sub(r"\s*\bq\. ?v\.?", "", part).strip(" ,.!—-")
        part = re.sub(r"(?:[ ,;]+(?:and |or )?\b(?:lit|fig)\b\.?)+$", "", part).strip(" ,;")          # "To stumble, falter, lit. fig."
        part = re.sub(r"^(?:(?:[Ss]ometimes |[Aa]lso |but |and )*(?:[Uu]sed (?:also |freely |sometimes )?(?:as )?|as )(?:ad|adj|a|prep|interj|conj|subs|s|s [mfn](?: ?&? ?[mfn])*)[.,]? )(?=[A-Z])", "", part)
        part = re.sub(r"(?:^|[ ,;]+)[Ii]n (?:comp|con)\.?$", "", part)
        part = re.sub(r"\bIII(?=[- ][a-z])", "Ill", part)              # typed for "Ill-fame"
        part = re.sub(r"(?<=[a-z,;.] )(?<!\ban )(?<!\bwith )(?:A|An|The|To|That|In|Of|One)(?= [a-z])", lambda m: m.group(0).lower(), part)
        part = re.sub(r"^(?:the or an?|an?|the)\s+(?=\S)", "", names.lower(part), flags=re.I)
        for short, full in SPELLED_OUT:
            part = re.sub(short, full, part)
        part = re.sub(r"^imit\.? of\b", "imitative of", part, flags=re.I)
        part = re.sub(r"^imit\.?,? ", "imitative, ", part, flags=re.I)
        part = re.sub(r"\betc$", "etc.", names.lower(part))
        part = re.sub(r"(?<=\bfig\. )[A-Z][\w'-]*", lambda m: names.lower(m[0]), part).replace("\u2025", ":")
        if part and re.search(r"[^\W\d_]", part) and not BARE.fullmatch(part) and not GRAMMAR.fullmatch(part):
            out.append(part)
    if any(re.search(r"[A-Za-z]{2}", p) for p in out):           # a bare Marathi word says nothing beside a definition
        out = [p for p in out if re.search(r"[A-Za-z]{2}", p)]
    if out and (figurative or register):
        out[0] = f"({'fig.' if figurative else (register[1] or register[2]).lower()}) {out[0]}"
    return out


INSERTED = (                                          # "mendicants who, to extort alms, strike their heads"
    re.compile(r"\b(which|that|whose|whom|where|when|and|or|but|as|because), [^,;:]{4,90}, (?=[a-z])(?!(?:and|or|nor|but)\b)"),
    re.compile(r"\b(who), [^,;:]{4,90}, (?=[a-z])(?!(?:and|or|nor|but|the|an?)\b)"),
    re.compile(r"()(?<=[a-z])(?:, (?:in|on|at|by|with|during|after|before|under|from|through|to|upon|among|amongst|according)\b[^,;:]{2,90})+, "
               r"(?=(?:of|for|towards) )"),
)


def shorten(clause: str, limit: int) -> str:
    """A clause that is too long, without its insertions, ended at a comma or else before a word that opens a further phrase."""
    if len(clause) <= limit:
        return clause
    for pattern in INSERTED:
        m = pattern.search(clause[:limit + 60])
        if m and m.start() < limit:
            return shorten(clause[:m.start()] + m.group(1) + " " + clause[m.end():], limit)
    parted = re.search(r"\s(?:who|which|that|whose|whom|where|when),", clause[:limit])
    if parted and parted.start() >= 8:                       # "a partner who, after the division, …"
        return _tidy(clause[:parted.start()])
    head = clause[:limit + 1]
    at = head.rfind(", ")
    if at >= 15:
        return _tidy(head[:at])
    cuts = [m.start() for m in BREAK.finditer(head) if m.start() >= 12]
    for cut in reversed(cuts):
        short = _tidy(clause[:cut])
        if len(short) >= 12:
            return short
    return _tidy(head[:head.rfind(" ")])


def _closed(text: str) -> str:
    """With both quotation marks, where the cut took one away."""
    text = re.sub(r'(^|[ (])" (?=\w)', r'\1"', text)
    if text.count('"') % 2:
        text = f'{text}"' if re.search(r'(?:^|[ (])"[^"]*$', text) else text.replace('"', "")
    return text


def _tidy(text: str) -> str:
    """Without the function words that a cut leaves at the end."""
    words = text.rstrip(" ,;:-").split(" ")
    while len(words) > 2 and words[-1].lower() in SMALL:
        words.pop()
    return " ".join(words).rstrip(" ,;:-")


# "Terms of endearment for …" stands after several headwords, and each row holds one of them
ONE_OF_SEVERAL = re.compile(
    r"^(term|name|word|phrase|form|title|epithet|particle|interjection)s (?!and\b|or\b|falling\b|of two\b|in popular\b|.*\brespectively\b)"
    r"|(?:^|(?<=; ))(?!one of|some of|see )((?:(?!to )[a-z-]+(?:,|,? or|,? and)? ){1,6}?(?:term|name|word|phrase|form|title|epithet))s "
    r"(?=(?:for|to express|expressing|answering|of the word|of reviling|in which)\b|of [\u0900-\u0963])")


# "A light or slighting term for the neck" says of a word for the neck how it is used: "neck (light or slighting term)"
TONE = "(?:" + "|".join(
    """abusive adulatory affected affectionate allusive angry auspicious burlesque cant careless clumsy coarse collective
    commiserating comprehensive contemptuous covert descriptive disparaging easy emphatic endearing expressive facetious familiar
    fanciful fondling free general generic honorable humble humorous indefinite indifferent indiscriminate ironical irrisive
    jeering jocose laudatory lax light lively loose low lowly ludicrous opprobrious petulant poetical polite popular reproachful
    respectful reviling scornful significant slighting sneering tender unspecific vague vilifying vulgar""".split()
) + ")"
CALLED = (r"(?:term(?: of (?:compellation|mention|address)(?: (?:or|and) (?:mention|address))?)?(?: (?:or|and) (?:designation|epithet|name))?"
          r"|(?:designation|epithet|name) or term|word|phrase|expression)(?= for\b)|(?:name|epithet|appellation|designation|title)")
TERM_FOR = re.compile(
    rf"(\([a-z.]+\) )?((?:rather )?{TONE}(?:(?:,| (?:and|or)|, (?:and|or))(?: an?| also| rather)? {TONE})* (?:{CALLED})) (?:for|of) (?:the |an? )?([^(]+)")
ALSO_FOR = re.compile(r"(?:also )?(?:for|of) (?!example)(?:the |an? )?([^(]+)")


def _named(text: str, names: Names) -> str:
    """The thing first and the tone of the word after it, where the book has them the other way round."""
    parts, out = text.split("; "), []
    while parts:
        m = TERM_FOR.fullmatch(parts[0])
        if not m:
            out.append(parts.pop(0))
            continue
        things = [m[3]]
        while len(parts) > 1 and (more := ALSO_FOR.fullmatch(parts[1])):
            things.append(more[1])
            parts.pop(1)
        parts.pop(0)
        things = [re.sub(r"(,|\b(?:and|or|especially))(?: also)? for (?=\w)", r"\1 ", t) for t in things]
        things = [t if re.match(r"\w+ [A-Z]", t) else names.lower(t) for t in things]
        tone = re.sub(r"\b(and|or) an? ", r"\1 ", m[2])
        out.append(f"{m[1] or ''}{'; '.join(things)} ({tone})")
    return "; ".join(out)


# A noun has no sense "To …": in "«फते» Victory. «फते होणें» To be successful. 2 To succeed", the phrase has it.
OF_A_PHRASE = re.compile(r"(?:\([a-z.]+\) )?to (?!(?:the|an?|any|one|or|this|that|his|its|heart's|what|such)\b)")
APPLIED = re.compile(r"(?:\([a-z.]+\) )?applied\b")


# what stands after a definition: "Foot (of a bed, hill, field &c.)", "To spit—a cat"; group 2 is the thing that it is said of
AFTER = re.compile(r"[ ,;:.]*(?:\(([^()]+)\)|—\s*([^.;:—()]*[^\s.;:,—()]))")
NOTHING = re.compile(                                 # what such a place may hold besides
    r"(?:used with|and|also|but|or|with|which|not|no)\b|-|.*\bpreferable\b|(?:used ?)?(?:especially|generally|opp|as opp|as disting|fig|est)?$"
)
SAID_OF = re.compile(r"(?:of|as|in|on|by|to|such as|opposed|especially|particularly|only|chiefly|used|whether|sown|kept|considered)\b"
                     r"|\w+ing\b(?! [a-z]+(?:s|er)\b)")


def _limited(text: str, body: str, names: Names, kind: str, limit: int) -> str:
    """A meaning of one or two words with the bracket that limits it, because "foot" or "to spit" alone says too much."""
    if ";" in text or "(" in text or len(text.removeprefix("to ").split()) > 2:
        return text
    body = re.sub(r"&c\b\.?", "etc\u2024", re.sub(r"\bpat\. or mat\.", "paternal or maternal", plain(body)[:400]))
    for short, full in SPELLED_OUT:
        body = re.sub(short, full.replace(".", "\u2024"), body)
    at = re.search(rf"(?<!\w){re.escape(text)}(?!\w)", body[:60 + len(text)], re.I)
    m = AFTER.match(body, at.end()) if at else None
    if not m:
        return text
    said = re.split(r"(?<=[\w\u2024]) (?:Ex|See|Pr|Opp|v|q)(?=[ .]|$)|\u2024 (?=[A-Z])", m[1] or m[2])[0]
    said = re.sub(r",? and fig$", "", said.strip(" .,;:")).replace(" & ", " and ")
    if NOTHING.match(said):
        return text
    if m[2]:
        said = re.sub(r"^(?:used|spoken|said) (?=(?:(?:especially|particularly|only|chiefly) )?of |in )", "", said)
        if kind != "noun" and not SAID_OF.match(said):
            said = f"of {said}"
    said = re.sub(r"(?<=[\u0900-\u097f] )(?:The|An?)(?= )", lambda a: a[0].lower(), names.lower(said) if " " in said else said)
    said = _closed(shorten(re.sub(r"etc\b\u2024?", "etc.", said), limit - len(text) - 3)).replace("\u2024", ".")
    return f"{text} ({said})"


def gloss(body: str, names: Names, kind: str = "", limit: int = LIMIT) -> str:
    """The leading clause of every sense, then further clauses of the first senses while they fit.

    ``kind`` is "verb", "noun", "adj" or nothing; it decides whether a sentence on use may stand before the definition
    and whether a sense may begin with "To …".
    """
    table = [c for c in (clauses(s, names, kind) for s in senses(body)) if c]
    said = [[part for part in c if not (NAMING.fullmatch(part) or ABOUT.fullmatch(part))] for c in table]
    table = [c for c in said if c] or table
    if table and kind != "verb" and not re.match(r"(?:\([a-z.]+\) |with [^:]*: )?to ", table[0][0]):
        table = table[:1] + [c for c in table[1:] if not OF_A_PHRASE.match(c[0]) or kind != "noun" and re.match(r"to be ", c[0])]
    if not table:
        alone = re.match(r"\W*(Hence|Sometimes|Often|Also|Thus|As|So|With)\b(?=\W|$)", plain(re.sub(r"_[^_]*_|\([^()]*\)|\b[CRWSP]\b", "", body)))
        return alone.group(1).lower() if alone else ""
    chosen: dict[tuple[int, int], str] = {(0, 0): _closed(shorten(table[0][0], limit))}
    size = len(chosen[0, 0])
    order = [(i, 0) for i in range(1, len(table))] + [(i, j) for i in range(len(table)) for j in range(1, len(table[i]))]
    for i, j in order:
        text = _closed(table[i][j])
        if j and kind != "verb" and text.startswith("to ") and not any(k[0] == i for k in chosen):
            if not APPLIED.match(table[i][0]):               # "A cloth …; to hold grain" says nothing without the cloth
                continue
            text = f"applied {text}"                         # "Applied to a prosing fellow; also to a dull one"
        if text in chosen.values():
            continue
        if size + 2 + len(text) > limit:
            continue
        chosen[i, j] = text
        size += 2 + len(text)
    text = ONE_OF_SEVERAL.sub(lambda m: (m[1] or m[2]) + " ", "; ".join(chosen[k] for k in sorted(chosen)))
    return _limited(_named(text, names), body, names, kind, limit)
