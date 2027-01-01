"""Read one article of Candrakanta abhidhana as DSAL gives it.

    <hw>গুলী</hw> … [সং. গুলিকা] বি. হিলৈত ভৰাই মৰা … গুটি; <eng>a bullet</eng>. <b>2</b>। মাছ ধৰা …
    <b>গুলী মাৰ্</b> হিলৈৰে … <eng>to shoot …</eng>. সক. ধা. <b>গুলীয়া</b> গুলীৰে আঘাত কৰ্; …

An article is a list of parts: the headword's numbered senses, then words in bold with senses of their own.
Labels, origin, definition, English and examples of every sense are kept apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

AS = "\u0980-\u09ff"
BOLD = re.compile(r"<b>(.*?)</b>", re.S)
TAG = re.compile(r"</?(?:b|i|eng|sup|sub|br|hw|span|ch)\b[^<>]*>", re.I)

# word classes; the text has several misprints of each (বিম., বণ.)
CLASSES = [
    (r"(?:স|সংখ্যা)\. ?(?:বিণ|বি)\.", "num"), (r"(?:পাঁচ|পাঁচনী)\. ?(?:ধা|ক্ৰি)\.", "verb caus"),
    (r"(?:অস|অসমা)\.? ?ক্ৰি\.", "conjunctive-participle"),
    (r"ক্ৰি[. -]*(?:বিণ|বিন|বি|বণ) ?\.", "adv"), (r"ক্ৰিয়া[- ]?বিণ(?:\.|েষণ)", "adv"),
    (r"(?:বিশেষণ|বিণঃ|(?:বিণ|বিন|বিম|বণ|বিৱ|হিণ|যিণ) ?\.|বিণ।|বিণ(?= ))", "adj"), (r"(?:বিশেষ্য|(?:বি|বিশে) ?\.|বিঃ|বি।)", "noun"),
    (r"(?:সৰ্ব্ব|সৰ্ব|সৰ্ৱ|সৰ্ব্বনাম)\.", "pron"), (r"(?:অব্য|অব|অব্যয়)\.", "indecl"),
    (r"(?:সক্?|সৰ্ক|সঁক)\.? ?(?:ধা|বা|ধ|ক্ৰি|ঘা)\.", "verb tr"), (r"(?:অক্?|অৰ্ক)\.? ?(?:ধা|বা|ধ|ক্ৰি|ঘা)\.", "verb intr"), (r"অ\. ধা\.", "verb intr"),
    (r"সক\.", "verb tr"), (r"অক\.", "verb intr"), (r"ধা\.", "verb"), (r"ক্ৰি\.", "verb"),
    (r"কৃ\. ?বিণ\.", "adj"), (r"(?:কৃদ|কদ|কৃৎ|কৃ)\.", "agent"), (r"(?:স্ত্ৰী|স্ত্ৰীং|স্ত্রী)[.,]", "f"), (r"নাম-? ?ধা\.", "verb"), (r"(?:পুং|পুংলিঙ্গ)\.", "m"),
    (r"(?:উপস|উপসৰ্গ)\.", "prefix"), (r"(?:উপশ|প্ৰত্য|প্ৰত্যয়)\.", "suffix"), (r"(?:বহু|ব\. ব)\.", "pl"),
]
CLASS = re.compile("(?:" + "|".join(f"(?P<c{i}>{pattern})" for i, (pattern, _) in enumerate(CLASSES)) + r")[ ,;]*(?:আৰু |বা )?")
OLD = re.compile(r"\((?:পু|পূ|প|গু)[.,]? ?অ(?:\.|।)? ?\)[ ,;]*")
WHOLE = re.compile(rf"\((?:পু|পূ)\. ?অ\.\)(?! ?[{AS}]+(?![{AS}]*\.))[ ,;]*|^(?:পু|পূ)\. ?অ\.?[ ,;]*(?=$|(?:সং|প্ৰা|হি|ফা|আ|ব)\.)")
#                    (পু. অ.) or [পু. অ.] says it of the headword, but in [সং. তত্ৰ, (পু. অ.) তহিত] of an older form
FIELD = re.compile(r"\((বুৰঞ্জী|পদ্যত|ভকতীয়া মাত|পুথি|ব্যাকৰণ|জ্যোতিষ|জ্যামিতি|গণিত|পাটীগণিত|অঙ্কশাস্ত্ৰ|ভূগোল|আয়ুৰ্ব্বেদ|সঙ্গীত|মুদ্ৰা)\)[ ,;]*")
#                    used in the chronicles, in verse, by devotees, in manuscripts; then fields of learning
ROUND = re.compile(r"\(((?:সং|হি|ফা|আ|অ|ই|ইং|অনুক|পু\. অ(?=\. ))\.[^()]*)\)[ ,;]*")            # an origin in parentheses instead of brackets
NUMBER = re.compile(r"^\s*(\d{1,2})\s*[।.]?\s*$")
COUNTED = re.compile(rf"(?:\u09df|\u09dfা|ম|মা|মী|ৰ্থ|ষ্ঠ|ৰ|ৰে|ৰপৰা|টা|টি|খন|জন|গুণ|বিধ|ভাগ)(?![{AS}])")          # 3য় স্কন্ধ, 20টা


@dataclass
class Sense:
    number: int = 1
    tags: list[str] = field(default_factory=list)
    old: bool = False                                    # labelled (পু. অ.), Old Assamese
    origin: list[str] = field(default_factory=list)      # square brackets that give the origin
    definition: str = ""                                 # Assamese
    english: list[str] = field(default_factory=list)
    examples: list[tuple[str, str]] = field(default_factory=list)      # (text, source)
    see: list[str] = field(default_factory=list)         # "X" চোৱাঁ
    which: list[int] = field(default_factory=list)       # "X" শব্দৰ 2য় অৰ্থ চোৱাঁ: only this meaning of X
    fields: list[str] = field(default_factory=list)      # where the word is used
    without: frozenset[str] | None = None        # for a meaning said where the word stands in bold once more: its spellings that are missing there

    @property
    def says(self) -> bool:
        """Whether there is more than labels and an origin."""
        return bool(self.definition or self.english or self.examples or self.see)

    @property
    def only_remark(self) -> bool:
        """Whether a remark in parentheses is all that there is: "(সৰু থোক বুজাবলে) **থুকি**", "(for a small bunch)"."""
        return self.says and not (self.english or self.examples or self.see or re.sub(r"\([^()]*\)", "", self.definition).strip(" .।;,"))


@dataclass
class Part:
    heads: list[str]                                     # the words in bold; empty for the headword itself
    senses: list[Sense] = field(default_factory=list)
    after: int = 0                                       # how many senses of the headword stand before it


def clean(html: str) -> str:
    """The markup in one form: ``<b >`` → ``<b>``."""
    html = re.sub(r"<\s*(/?)\s*(b|eng|i|sup|ch|hw|span)\b[^<>]*>", lambda m: f"<{m.group(1)}{m.group(2).lower()}>", html, flags=re.I)
    html = re.sub(r"</?(?:span|ch)>|<\?>", "", html)                                            # <?> is DSAL's sign for a lost letter
    html = re.sub(r"</b>(\s*)<b>(?!\s*\d{1,2}\s*[।.]?\s*</b>)", r"\1", html)
    return re.sub(r"\s+", " ", html).strip()


def plain(html: str) -> str:
    return re.sub(r"\s+", " ", TAG.sub("", html)).strip()


def pieces(body: str, native: str = "") -> list[tuple[str, str]]:
    """``(kind, text)``: "number" (a new sense), "head" (a word in bold with a meaning of its own) or "text"."""
    native = native or "<"                               # nothing contains it
    out, start, last = [], 0, 1
    for found in BOLD.finditer(body):
        bold, before, after = re.sub("- ", "-", plain(found.group(1))), body[:found.start()], body[found.end():]     # "অৰ্থ- শাস্ত্ৰ"
        if before.count("<eng>") > before.count("</eng>"):
            continue
        number = NUMBER.match(bold)
        stop = number and (re.search("[।.]", bold) or re.match(r"\s*[।.]", after))
        if number and not stop:                          # "2 স্থিৰ", the stop is missing
            stop = int(number.group(1)) == last + 1 and re.search(r"[.।;)>]\s*$", before) and re.match(rf"\s*[{AS}(<]", after)
            stop = stop and not COUNTED.match(after)
        if stop and before.count("[") <= before.count("]"):
            kind, text, last = "number", number.group(1), int(number.group(1))
        elif re.search(f"[{AS}]", bold) and not re.match(rf"\s*{LOOK.pattern}", after):
            left = plain(before)
            if len(re.findall('["“”]', before[before.rfind("eng>") + 1:])) % 2 or left.count("[") > left.count("]") or left.count("(") > left.count(")"):
                continue
            if left and not re.search(r"[.।;:,)\]>*\"“”]$|</eng>$|[.।;] ?-$", re.sub("</?b>", "", before).strip()) and not SHORT.search(left):
                continue
            if not bare(left) and native not in bold and re.match(r"\s*(?:;|[^\s<।.,;\[(])", after) and not re.match(rf"\s*(?:{LABEL.pattern})", after):
                continue                                 # the first words of the definition, in bold by mistake
            kind, text, last = "head", bold, 1
        else:
            continue
        out.append(("text", body[start:found.start()]))
        out.append((kind, text))
        start = found.end() + (len(re.match(r"\s*[।.]?", after).group(0)) if kind == "number" else 0)
    out.append(("text", body[start:]))
    return out


REMARK = re.compile(r"(?:[.।;]|</eng>)\s*(\([^()]*\))[ ,;]*$")


def trailing(text: str, origins: bool = True) -> tuple[str, str]:
    """Cut the labels at the end of ``text`` that belong to the bold word or number after it: ``…</eng>. বিণ. ``

    So does a remark in parentheses: ``…; (সমনীয়াক) <b>হোঁৱাঁ</b>``, "to one's equal".
    """
    text = re.sub(r"(?<=[.।;]) ?-\s*$", "", text)         # "ক্ৰি. বিণ. -বেশে"
    remark = REMARK.search(text) if origins else None
    if remark and not re.search("[\"“”]\\s*[।.,;]?\\s*$", text[:remark.start(1)]):       # else it is the source of a quotation
        text, found = trailing(text[:remark.start(1)])
        return text, found + remark.group(1) + " "
    short = SHORT.search(text)
    if short:                                            # a label without its stop
        text = f"{text[:short.end(1)]}. "
    found = re.search(r"(?:(?<=[.।;>)\],ঃ\"“”])|^)\s*((?:(?:" + "|".join(p for p, _ in CLASSES) + r")[ ,;]*(?:আৰু |বা )?|"
                      + OLD.pattern + (r"|\[[^\[\]]*\][ ,;]*" if origins else "") + r")+)$", text)
    return (text[: found.start()], found.group(1)) if found else (text, "")


ORIGIN = re.compile(r"\[([^\[\]]*)\]?")
LOOK = re.compile(f"(?<![{AS}])(?<!ভাবি )(?:চোবাঁ|চোৱাঁ|চোৰাঁ|চোবাঃ|চোবঁ|চোঁবা|(?<=[\"”'’] )(?:চোবা|চাওক))(?![{AS}])\\s*[।;,.]?")        # "see", with its misprints
QUOTED = re.compile(f"(?:[\"“]|(?<![{AS}])['‘])(.+?)(?:[\"”]|['’](?![{AS}])|ঠ?$)")
OF_IT = re.compile("(?:\\s*(?:শব্দ|ধাতু|মাছ))?(?:ৰ\\s[^\"“”'‘’]*অৰ্থ|\\s*\\([^()]*অৰ্থ\\)?)?\\s*$")          # "X" শব্দৰ 2য় অৰ্থ চোবাঁ
EXAMPLE = re.compile(r'(?:(?:যেনে|যথা)\s*[-–,;:.]*\s*)?["“”]([^"“”]*)["“”]?\s*[।,;]?\s*(\((?:[^()]|\([^()]*\))*\))?')
SHORT = re.compile(r"(?:^|[.।;)\]\"“”>A-Za-z]) *(বি|বিণ|স্ত্ৰী|পুং|সক|অক|ধা|ক্ৰি|কৃদ) *-?$")                     # a label without its stop before a word in bold
LABEL = re.compile(f"(?:{OLD.pattern}|{CLASS.pattern})")
GLOSS = re.compile(rf"\s*(?!{OLD.pattern})(\([^()\[\]<>]*\))[ ,;.]*(?={LABEL.pattern})")                # the meaning of the word that is named as the origin


def bare(text: str) -> str:
    """What is left of a text without its labels and origins."""
    text = ORIGIN.sub("", re.sub(r"\[[^\[\]]*\]\s*(?:\([^()]*\)\s*$)?", "", text))
    return LABEL.sub("", FIELD.sub("", ROUND.sub("", text))).strip(" .।,;")


def labels(text: str, out: Sense) -> str:
    """Take what stands before the definition, in any order: class, (পু. অ.) and the origin in square brackets."""
    while True:
        text = text.lstrip(" ,;।.")
        old, label = OLD.match(text), CLASS.match(text)
        if old:
            out.old, text = True, text[old.end():]
        elif label:
            tags = next(CLASSES[int(name[1:])][1] for name, value in label.groupdict().items() if value)
            out.tags += [tag for tag in tags.split() if tag not in out.tags]
            text = text[label.end():]
        elif text.startswith("["):
            origin = ORIGIN.match(text)
            inside, text = plain(origin.group(1)).strip(), text[origin.end():]
            if WHOLE.search(inside):
                out.old, inside = True, WHOLE.sub("", inside).strip()
            closed = inside if inside.startswith("সং.") else inside.rstrip(". ") + "."
            misplaced = re.fullmatch(rf"((?:সং\. ?)?)({CLASS.pattern})", closed)          # [অক. ধা], [সং. বি.], but not [সং. বি]
            if misplaced:
                text = f"{misplaced.group(2)} {text}"
                inside = misplaced.group(1).strip()
            meaning = GLOSS.match(text) if inside else None                        # [অ. লাগ্] (গুটি ধৰ্) বিণ. ফলবান
            if meaning:
                inside, text = f"{inside} {meaning.group(1)}", text[meaning.end():]
            out.origin += [inside] if inside else []
        elif FIELD.match(text):
            out.fields.append(FIELD.match(text).group(1))
            text = text[FIELD.match(text).end():]
        elif ROUND.match(text):
            out.origin.append(plain(ROUND.match(text).group(1)))
            text = text[ROUND.match(text).end():]
        else:
            return text


def references(text: str, out: Sense) -> str:
    """Take out ``"X" চোবাঁ``, "see X". The name may stand without quotation marks: অকলবিৰ চোবাঁ."""
    done = ""
    while look := LOOK.search(text):
        before, text = text[:look.start()].rstrip(" (["), text[look.end():].lstrip(" )]?")
        start = max([m.end() for m in re.finditer(r"[;।]|\. ", before)], default=0)
        clause = OF_IT.sub("", before[start:])
        meant = before[start + len(clause):]
        names = QUOTED.findall(clause) or [name for name in clause.split(",") if name.strip()]
        if names and all(len(name.split()) < 4 for name in names):
            out.see += [re.sub(r"^(?:আৰু|বা) (?=.)|\s*\(.*$", "", name.strip(" .,-")) for name in names]
            out.which += [1] * ("প্ৰথম" in meant) + [int(number) for number in re.findall(r"\d+", meant)]
            before = before[:start] + re.sub(r"ব্যবহাৰৰ বাবে\s*$", "", clause[:clause.index(names[0])].rstrip(" (\"“'‘"))
        else:
            before += " " + look.group(0)
        done += before + " ; "
    return re.sub(r"\(\s*\)", " ", done + text) if done else text


def sense(text: str, number: int = 1, before: str = "") -> Sense:
    out = Sense(number)
    text = labels((before + " " + text).strip(), out)
    glosses = [(text.count("[", 0, m.start()) > text.count("]", 0, m.start()), plain(m.group(1)).strip(" .;,:"))
               for m in re.finditer(r"<eng>(.*?)(?:</eng>|$)", text)]
    out.english = [re.sub(r"^\(([^()]*)\)$", r"\1", value) for _, value in sorted(glosses, key=lambda g: g[0]) if value]    # the names of kinds, in a bracket, last
    text = plain(re.sub(r"<eng>.*?(?:</eng>|$)", " ; ", text))
    text = references(text, out)
    quoted = lambda m: len(m.group(1).split()) > 1 or m.group(0).startswith(("যেনে", "যথা"))
    out.examples = [(m.group(1).strip(), (m.group(2) or "").strip("() ")) for m in EXAMPLE.finditer(text) if quoted(m)]
    text = EXAMPLE.sub(lambda m: " " if quoted(m) else m.group(0), text)
    text = re.sub(r"\s*;(?:\s*[;.,।])+", ";", re.sub(r"\s+", " ", text))
    late = re.search(rf"\s*{OLD.pattern}[ ;,.।:-]*$", text)                 # সেবা কৰ্ (পু. অ.); যেনে-"…"
    if late:
        out.old, text = True, text[:late.start()]
    out.definition = text.strip(" ;,.।:-")
    return out


def outside(text: str) -> list[bool]:
    """For each character, whether it stands outside brackets, quotation marks and English."""
    out, depth, quote, english, tag = [], 0, False, False, False
    for i, c in enumerate(text):
        if c == "<":
            tag = True
            english = text.startswith("<eng>", i) or (english and not text.startswith("</eng>", i))
            quote = quote and not text.startswith(("<eng>", "</eng>"), i)          # a quotation never runs over English
        if not tag and not english:
            depth = max(0, depth + (c in "([") - (c in ")]"))
            quote ^= c in '"“”'
        out.append(not tag and not english and not depth and not quote)
        if c == ">":
            tag = False
    return out


def akin(word: str, native: str) -> bool:
    """Whether ``word`` begins as the headword does, the vowel signs left out."""
    a, b = (re.sub("[\u0981\u09bc\u09be-\u09cd\u09d7 -]", "", w) for w in (word, native))
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return same >= min(3, len(a), len(b)) and same > 0


WORD = f"[{AS}'-]+"


def runs(text: str, native: str, later: bool = False) -> list[tuple[str, str, str]]:
    """``(head, labels, text)``: a text cut where a label opens a sense without a number or a word in plain type.

    ``later`` says that the text does not begin the article.
    """
    cuts, free = [0], outside(text)
    for m in LABEL.finditer(text):
        left = plain(text[:m.start()])
        if m.start() > cuts[-1] and free[m.start()] and left and re.search(r"(?:[.।;>)\]\"“”]|(?:</eng>|[)\]]),)\s*$", re.sub(r"</?b>", "", text[:m.start()])):
            if bare(text[cuts[-1]:m.start()]):
                cuts.append(m.start())
        elif m.start() > cuts[-1] and free[m.start()]:   # a word in plain type before the label: "সৰ্পৰাজ বি. …"
            word = re.search(rf"[.।>]\s*({WORD}(?:\s?{WORD})?)\s*$", text[:m.start()])
            if word and word.start(1) > cuts[-1] and akin(word.group(1), native) and word.group(1).strip() != native:
                cuts.append(word.start(1))
    out = []
    for start, end in zip(cuts, cuts[1:] + [len(text)]):
        chunk, probe = text[start:end], Sense()
        head = re.match(rf"({WORD}(?:\s?{WORD})?)\s*(?={LABEL.pattern})", chunk) if start else None
        if head:
            out.append((head.group(1), "", chunk[head.end():]))
            continue
        rest = labels(chunk, probe)
        words = re.split(r"\s*[,;]\s*", rest.strip(" ।.;,"))
        if (start or later) and probe.tags and all(re.fullmatch(WORD, w) and akin(w, native) and w != native for w in words):
            out.append((", ".join(words), chunk[: len(chunk) - len(rest)], ""))                    # "স্ত্ৰী. সুৰূপা, সুৰূপিণী।"
        else:
            out.append(("", "", chunk))
    return out


def article(html: str, native: str = "") -> list[Part]:
    """The parts of an article, from the text after ``</hw>``."""
    parts, before = [Part([])], ""
    counts, current = {0: 1}, 0                          # the last sense number of each part
    items = pieces(clean(html), native)
    number = 1
    for place, (kind, text) in enumerate(items):
        if kind == "number":
            number = int(text)
            if current and number == counts[0] + 1 and (number != counts[current] + 1 or all(s.only_remark or not s.says for s in parts[current].senses)):
                current = 0                              # back to the headword's senses
            counts[current] = number
        elif kind == "head":
            parts.append(Part([word.strip(" .।") for word in re.split(r"\s*[;,]\s*", text) if word.strip(" .।")], after=len(parts[0].senses)))
            current, number = len(parts) - 1, 1
            counts[current] = 1
        else:
            following, then = "", items[place + 1][0] if place + 1 < len(items) else ""
            if then:
                text, following = trailing(text, then == "head")
            if then == "head" and place == 0 and not text.strip(" .।;,"):          # all that the article says of the headword itself
                if "[" in following or following and LABEL.match(items[place + 2][1].strip()):
                    parts[0].senses.append(sense(following))
                    continue
            within = current > 0 and (parts[current].senses or re.match(r"\s*[।.]", text))
            for head, own, run in runs(before + " " + text, native, number > 1 or bool(within)):
                if head:
                    parts.append(Part(head.split(", "), after=len(parts[0].senses)))
                    current, number = len(parts) - 1, 1
                    counts[current] = 1
                if run.strip(" .।;,") or own:
                    found, senses = sense(run, number, own), parts[current].senses
                    if senses and not found.says and not found.origin:              # a label that nothing follows
                        continue
                    if senses and not senses[-1].says and (senses[-1].number == number or not current):        # "[সং.] <b>1</b>। বি. …"
                        empty = senses.pop()
                        found.tags = empty.tags + [tag for tag in found.tags if tag not in empty.tags]
                        found.origin, found.old = empty.origin + found.origin, empty.old or found.old
                    senses.append(found)
            before = following
    return parts


def give_back(parts: list[Part], place: int, number: int) -> None:
    """Return the meanings of a word in bold from ``number`` on to the headword, which they continue.

    ``number`` 1 is for English that explains the headword: "… <b>মূধৰ মাৰলি</b>; <eng>a pole …</eng>".
    """
    word, headword = parts[place], parts[0]
    for found in [s for s in word.senses if s.number >= number]:
        word.senses.remove(found)
        if headword.senses and found.number == headword.senses[-1].number and not found.definition:
            headword.senses[-1].english += found.english
            headword.senses[-1].examples += found.examples
        else:
            headword.senses.append(found)


def take(parts: list[Part], place: int, numbers: list[int]) -> None:
    """Give a word in bold the headword's meanings of these numbers.

    The book sometimes goes on with the headword's numbers where it means the word just before: "… <b>2</b>। … <b>অভিমানী</b>
    proud. <b>4</b>। a proud person."
    """
    headword = parts[0]
    found = [s for s in headword.senses if s.number in numbers]
    if len(found) != len(numbers):
        raise ValueError(f"{parts[place].heads}: the headword has no meanings {numbers}")
    headword.senses = [s for s in headword.senses if s not in found]
    parts[place].senses += found
