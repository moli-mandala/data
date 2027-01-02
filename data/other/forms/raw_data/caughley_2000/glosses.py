"""The meanings of Caughley's dictionary in plain words: abbreviations written out, and "plant (sp.), vine" as "a kind
of plant, vine".  import_source.py uses it; meanings.csv holds the meanings that were written by hand instead."""

import re

MARKS = {  # the dictionary's abbreviations that stand in brackets
    "ch": "in chants", "ext": "by extension", "gen": "in general", "met": "metaphorically", "arch": "archaic",
    "myth": "in myths", "semimyth": "half mythical", "semi.myth": "half mythical", "cos": "in cosmology",
    "euph": "euphemism", "obsc": "obscene", "f": "female", "m": "male", "f./m": "female and male",
}
WORDS = {"esp": "especially", "usu": "usually", "lit": "literally", "opp": "opposite", "sm": "small", "arch": "archaic", "f": "female"}
DIALECTS = {
    "B": ("chepang_bujheli", "Bujheli"), "WD": ("chepang_western", "Western"), "ED": ("chepang_eastern", "Eastern"),
    "SW": ("chepang_southwestern", "South-western"), "NED": ("chepang_northeastern", "North-eastern"),
    "FE": ("chepang_far_eastern", "Far eastern"),
}
NAMED = re.compile(r"(?:^|[ -])(?:place|spirit|god|goddess|ancestor|clan|month|festival|demon)s?$")
# Words at the head of a meaning that are no verbs, in the entries of active verbs …
NO_VERB = set("""about able active afflicted aroused attracted available awake aware bent bold breathless breathtaking
bulging choked circling cold complaining covetous crackling crouching dazzled dead dirty discomforted dripping exposed
fast fluent frank free frequent frightening fulfilled full gnawing good hexed high hot in independent jammed kept lacerating
laden late light long-lasting loose low mournful noisy not numb obtuse oppressed overwhelmed pacified partly past pattering
pouring proud pulled pushing quarrelsome relentless right sensation separated shaken shameless sleepy talkative thin torn
trembling trickling tumbling unavailable unevenly united unoccupied upset wearing willing""".split())
# … and those that are verbs in the entries of verbs of state and feeling
VERB = set("""abrade accept ache adhere affect agree answer appear be bear become begin belong bend bite blaze bleed break
breathe buckle build bulge carry catch cause cease change chip clarify collapse colour come conceive concentrate continue
cook cover covet crack crave cross crumple crush curve cut deal decrease defeat delay dent desire die disappear discard
discomfit discredit dislike displace disturb divide do drag draw dream droop echo emit encircle end exasperate exceed exist
expand extend fall feel find finish flap flash flitter flourish get give gnaw go grow hang harden harm have hear hurt hunger
improve increase insert inundate itch jam jut keep kneel know lack last lean lengthen lie lighten like lose make massage
measure meet mix mumble occur overcome overfill pain part patch perform prickle prosper protrude pull purse push reach
recall receive recover recuperate reduce relapse remain reply resonate return ripen rot rub run sag satisfy scold scratch
screen see seep settle shelter sink sit slope soften solidify sparkle speak spread sprout stand stick sting stretch strike
prevent live dwell eat whet submerge suffer suffice sulk supply surmount swell take tangle taper taste tear terminate think tickle tingle travel twist
visit want weaken weigh widen wish wobble wonder worry worsen yield adhere bear cool open""".split())


def article(noun):
    return f"{'an' if noun[0] in 'aeiouAEIOU' else 'a'} {noun}"


# Nouns that name the thing where they follow "X (sp.)": "plant (sp.), vine".
NOUNS = set("""algae ancestor bamboo banana basket beast bedrock bee beetle bivalve blouse bowl bread buffalo bull bullfrog bullrush burr bush
caterpillar catfish centipede cicada civet climber cockroach coil corn cow creeper cricket dove earth eel falcon father fern fig firefly
flower fly frog grain grass grasshopper grub gruel headwrap hell hornet hyena itch-mite jasmine kingfisher leech lemon lily
loincloth lotus maggot mango mantis marigold midge millet mite molar monkey moth mouse mud-wasp mushroom mustard nettle orchid owl palm palm-tree pigeon
pine pot pouch puck puffball pumpkin quartz rambler rat rice rodent rooster rose sandfly scorpion shawl shieldbug
shrub skirt snail snipe sorghum spider sprite squirrel sugarcane swallow taro termite thorn tiger toad tomato tooth tree turban
vine viper vulture waistcoat warbler wasp weed woodpecker worm yam click-beetle thorn-plant owlet""".split())
LINK = (r"(?:with|of|in|for|from|that|which|used|like|on|at|to|causing|living|found|having|by|whose|where|who|made|growing|eaten"
        r"|worn|lives|associated|near|as|especially|esp\.|making|but|said|because|mixed|its|their)\b")
VERBS = re.compile(r"(?:eating|feeding|hanging|creating|afflicting|assisting|aiding|inhabiting|carrying|covering|clinging|frequenting|using|eats|lives|makes|steals|calls|grows|clings|nests|stings|sleeps|hides|gives|contains|causes|leaves patterns|gets|helps|teaches|puts|turns|enters|does)\b")
PARTS = re.compile(r"(?:leaves|leaf|flowers?|seeds?|fruit|stems?|stalks?|stripes?|markings|back|breast|wings|body)$")
NAME = re.compile(r"(?:(?:[a-z-]+ )*(?:variety|varieties|species|type|genus|family)\b|(?:a |an |the )?[A-Z])")
MARK = r"(?: \((?:%s)\.?\??\))*" % "|".join(re.escape(mark) for mark in MARKS)
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Aug\.|Sept\.)"


def pieces(text):
    """The text divided at the commas and dashes that stand outside brackets."""
    depth, found = 0, [""]
    for sign in re.split(r"(, | - | – |[()])", text):
        depth += (sign == "(") - (sign == ")")
        if sign in (", ", " - ", " – ") and depth == 0:
            found.append("")
        else:
            found[-1] += sign
    return [piece.strip() for piece in found if piece.strip()]


def describe(tail, named=False):
    """What follows 'X (sp.)': names of the thing stay, everything else goes into one pair of brackets, so that
    'ant (sp.), black' is not taken for a word for black."""
    names, rest, late, marks = [], [], [], ""
    tail = re.sub(rf"({MONTH}) - ((?:mid )?{MONTH})", r"\1–\2", re.sub(r"^(?:,| -)? *(?:- )?", "", tail))
    for piece in pieces(tail):
        end = re.search(MARK + "$", " " + piece).group(0)
        if end and "(gen" not in end:
            marks += end if end not in marks else ""
            piece = (" " + piece)[:-len(end)].strip()
            if not piece:
                continue
        found = re.match(r"((?:(?!%s|\().)*)(.*)$" % LINK, piece)
        phrase, more = found.group(1).strip(), found.group(2).strip()
        bare = re.sub(r"[?]$", "", phrase)
        name = NAME.match(phrase) and not PARTS.search(bare)
        if phrase and not named and not VERBS.match(piece) and (name or bare.split(" ")[-1].lower() in NOUNS):
            second = re.match(r"\((?:or |[A-Z]|barna\)|[a-z]+\?\)|in general\)|gen\.\))[^()]*\)?(?: or .*)?", more)
            if name and not more.startswith("("):
                phrase, more = piece, ""
            elif second:  # a second scientific name: "Mucuna pruriens (or nigricans)"
                phrase, more = f"{phrase} {second.group(0)}", more[second.end():].strip()
            (late if rest else names).append("a fly" if phrase == "fly" else phrase)  # not the verb
        else:
            rest.append(piece); more = ""
        if more:
            rest.append(more)
    inner = ", ".join(re.sub(r"\s*\(([^()]*)\)", lambda m: f", {MARKS.get(m[1].strip('.'), m[1])}", piece).strip(", ") for piece in rest if piece.strip(", "))
    return "".join(f", {name}" for name in names) + (f" ({inner})" if inner else "") + "".join(f", {name}" for name in late) + marks


def species(part, name, verb):
    """X (sp.), a specific kind of X: 'a kind of X'; for places, gods and months 'name of a X'."""
    found = re.search(r",? \(sp\.?(\?)?\),?", part)
    if not found:
        return part
    head, tail = part[:found.start()], part[found.end():]
    tail = re.sub(r",? \(sp\.?\??\)(,?)", r"\1", tail)
    lead = re.match(r"\s*", head).group(0); head = head.strip()
    if head.startswith("have "):
        head, second = re.match(r"have ([^,]*)(?:, (taste|smell))?$", head).groups()
        head = "have a certain " + head
        tail = f", or {second}{tail}" if second else tail
    elif head == "call" and verb:
        head = "make a certain call"
    elif name or NAMED.search(head):
        name = True; head = "name of " + article(head)
    elif not re.match(r"(?:a )?(?:type|kind|sort) of ", head):
        head = "a kind of " + re.sub(r"^an? ", "", head)
    return lead + head + ("?" if found.group(1) else "") + describe(tail, name)


def meaning(gloss, kind):
    """(meaning, dialects, remarks): a gloss of the dictionary in plain words; kind is its word class."""
    remarks, dialects = [], []
    for form in re.findall(r" ?\{([^}]*)\}", gloss):
        remarks.append(f"form of the morpheme {form}")
    text = re.sub(r" ?\{[^}]*\}", "", gloss)
    for mark in re.findall(r"\(([A-Z]{1,3})\.?\)", text):
        if mark in DIALECTS: dialects.append(mark)
    text = re.sub(r"[,;]? \((?:%s)\.?\)" % "|".join(DIALECTS), "", text)
    text = re.sub(r"\s+([,;:)])", r"\1", re.sub(r";(?=\S)", "; ", text)); text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"(,)(\s*,)+", ",", text); text = re.sub(r"[,;:]\s*$", "", text)
    verb, act = kind[:1] == "v", kind.rstrip(".") in ("vt", "vi", "vit", "v")
    parts = [species(part, kind == "nn.", verb) for part in text.split(";")]
    if verb:
        for n, part in enumerate(parts):
            lead = re.match(r"\s*((?:\([^()]*\) )?)([A-Za-z'-]+)", part)
            if lead and (act and lead.group(2).lower() not in NO_VERB or not act and lead.group(2).lower() in VERB):
                parts[n] = part[:lead.start(1)] + "to " + part[lead.start(1):]
    text = ";".join(parts)
    text = re.sub(r"\(((?:semi\.?)?[A-Za-z]{1,4}(?:\./m)?)\.?(\??)\)", lambda m: f"({MARKS[m.group(1).lower()]}{m.group(2)})" if m.group(1).lower() in MARKS else m.group(0), text)
    text = re.sub(r"\b(esp|usu|lit|opp|sm|arch|f)\.(\w?)", lambda m: " ".join(filter(None, [WORDS[m.group(1)], m.group(2)])), text)
    text = re.sub(r"(\d)\s*(cm|mm|m|kg)\.?(?= diam| |,|;|\)|$)", r"\1 \2", text)
    text = re.sub(r"(?:in )?diam(?:\.|eter)", "in diameter", text)
    if kind == "excl.":
        text = re.sub(r"^of ", "exclamation of ", re.sub(r"^(emphatic|introductory)\b", r"\1 exclamation", text))
    return re.sub(r"\s+", " ", text).strip(), dialects, remarks
