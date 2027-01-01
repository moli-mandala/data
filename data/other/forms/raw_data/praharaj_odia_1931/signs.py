"""The works that the quotations of Praharaj's Odia dictionary (1931-1940) are taken from.

cite(text) reads the source of a quotation, such as "ଅଇଣ୍ଠା ପୋଛିବାରେ କିଁପା ଅଛୁ ମାତି।
କୃଷ୍ଣସିଂହ, ମହାଭାରତ, ବିରାଟ।", and returns a list of (sign, locator) pairs, here
[("କୃଷ୍ଣସିଂହ, ମହାଭାରତ", "ବିରାଟ")]. The list is empty for proverbs, riddles, nursery rhymes,
songs without an author, and examples that the dictionary made up itself. A sign is the name
of the author and the title in one spelling, whatever the book prints; signs.txt beside this
file lists them all.

The book prints comma, full stop, dash or nothing between author and title, joins or splits
the words of a title and misspells many of them. So names are compared without spaces and
marks, with similar letters taken as one, and long ones may have a few wrong letters.
"""
import re
from pathlib import Path

SAME = str.maketrans("ଵୱଯୟଶଷଣଳଈଊଢଠୀୂୈୌଙ", "ବବଜଜସସନଲଇଉଡଟିୁେୋନ")
SAME.update({ord("ଁ"): None, ord("ଂ"): "ନ", 0x0B3C: None, 0x0B5C: "ଡ", 0x0B5D: "ଡ"})
LETTER = re.compile(r"[\u0b01-\u0b63\u0b71]")
PRECEDED = re.compile(r"[\u0b01-\u0b63\u0b71A-Za-z0-9][\s,.'‘’]*$")
STOP = re.compile(r"[।॥|?!;()\[\]{}\"“”<>=/]|--|\d|[A-Za-z]")


def fold(text):
    """The letters of a text, similar ones as one, and the place of each in the text."""
    letters, places = [], []
    for place, char in enumerate(text):
        if LETTER.match(char):
            new = char.translate(SAME)
            if new:
                letters.append(new)
                places.append(place)
    return "".join(letters), places


def read_list(path):
    """names[author][title] = sign, titles[title] = sign, free[author] = sign, all folded."""
    names, titles, free, other_names = {}, {}, {}, {}
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    for line in lines:
        sign, spellings, authors = (
            [part.strip() for part in cell.split(" ; ")] for cell in (line + "||").split("|")[:3])
        sign, marks = sign[0].rstrip("*+ "), sign[0][-1]
        author, _, title = sign.partition(", ")
        alone = {fold(t)[0] for t in [title or author] + spellings if t.endswith("*")}
        spellings = [fold(title or author)[0]] + [fold(t)[0] for t in spellings if t]
        authors = [author] + [name for name in authors if name]
        if marks == "+":
            other_names[author] = authors
            free.update((fold(name)[0], sign) for name in authors)
            continue
        if title:
            for name in authors + other_names.get(author, []):
                names.setdefault(fold(name)[0], {}).update(dict.fromkeys(spellings, sign))
        if marks == "*" or not title:
            titles.update((t, sign) for t in spellings
                          if t == spellings[0] or t in alone or len(t) > 7)
    return names, titles, free


NAMES, TITLES, FREE = read_list(Path(__file__).with_name("signs.txt"))


def errors_allowed(length):
    return 0 if length < 5 else 1 if length < 9 else 2 if length < 13 else 3


def match(name, letters, start, loose):
    """The end of a name that begins at a place of the text, and how many letters are wrong,
    missing, added or swapped with the next one."""
    if letters.startswith(name, start):
        return start + len(name), 0
    allowed = errors_allowed(len(name)) if loose else 0
    if not allowed or start + len(name) - allowed > len(letters):
        return None
    part = letters[start:start + len(name) + allowed]
    if name[0] not in part[:2] and name[1] not in part[:3]:
        return None
    before, row = None, list(range(len(part) + 1))
    for i, a in enumerate(name, 1):
        before, last, row = last if i > 1 else None, row, [i]
        for j, b in enumerate(part, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (a != b)))
            if i > 1 and j > 1 and a == part[j - 2] and b == name[i - 2]:
                row[j] = min(row[j], before[j - 2] + 1)
        if min(row) > allowed and min(last) > allowed:
            return None
    end = min(range(len(row)), key=lambda j: (row[j], abs(j - len(name))))
    return (start + end, row[end]) if row[end] <= allowed else None


def best(names, letters, start, loose):
    """The name that begins at a place with the fewest wrong letters, the longest if equal."""
    found = [(m[1], -len(name), m[0], name) for name in names
             if (m := match(name, letters, start, loose))]
    if found:
        wrong, _, end, name = min(found)
        return name, end, wrong
    return None


def full(names, name, letters, start, end):
    """The end of the longest spelling of the same title at that place, even if misspelled."""
    ends = [m[0] for other in names if names[other] == names[name]
            and (m := match(other, letters, start, True))]
    return max([end] + ends)


def locator(text, places, end, length=30):
    """What follows a title, up to the next stop: the book of an epic, the song of a play.
    None if that is too long to belong to the title."""
    if end >= len(places):
        return ""
    place = places[end - 1] + 1
    while place < len(text) and not LETTER.match(text[place]) and not STOP.match(text[place]):
        place += 1
    stop = STOP.search(text, place)
    rest = text[place:stop.start() if stop else len(text)].strip(" .,;:—–-'’‘*")
    rest = rest.lstrip("\u0b01\u0b02\u0b03\u0b3c\u0b3e\u0b3f\u0b40\u0b41\u0b42\u0b43\u0b47\u0b48\u0b4b\u0b4c\u0b4d")
    return rest if len(rest) <= length and rest.count(" ") < 5 else None


def read(text):
    """The sources of a quotation as (sign, locator, what the book prints, reader used)."""
    letters, places = fold(text)
    words = [i for i, p in enumerate(places) if p == 0 or not LETTER.match(text[p - 1])]
    begins = {i for i in words if i and not PRECEDED.search(text[:places[i]])}
    word_ends = {i + 1 for i, p in enumerate(places)
                 if p + 1 == len(text) or not LETTER.match(text[p + 1])}

    def work(start, loose):
        """The best (wrong letters, -end, sign) for a work named at a place of the text."""
        hits = []
        for name, titles in NAMES.items():
            if m := match(name, letters, start, loose):
                if t := best(titles, letters, m[0], loose):
                    end = full(titles, t[0], letters, m[0], t[1])
                    hits.append((m[1] + t[2], -end, titles[t[0]]))
        if t := best(TITLES, letters, start, loose):
            rest = locator(text, places, t[1])
            if t[1] in word_ends and start and (rest is not None if start in begins else
                                                rest == "" and len(t[0]) > 7):
                hits.append((t[2], -t[1], TITLES[t[0]]))
        return min(hits, default=None)

    def author(start, loose):
        """The same for an author who is named alone or with a title that is not in the list."""
        if start in begins and (t := best(FREE, letters, start, loose)):
            if t[1] in word_ends and locator(text, places, t[1], 45) is not None:
                return t[2], -t[1], FREE[t[0]]
        return None

    for reader, loose in (work, False), (work, True), (author, False), (author, True):
        found, after = [], 0
        for start in words:
            if start >= after and (hit := reader(start, loose)):
                after = -hit[1]
                rest = locator(text, places, after, 45 if reader is author else 30)
                printed = text[places[start]:places[after - 1] + 1]
                found.append((hit[2], rest or "", printed, reader.__name__ + " loose" * loose))
        if found:
            return found
    return []


def clean(text):
    return re.sub(r"\s+", " ", re.sub("[\u200c\u200d]", "", text)).strip()


def cite(text):
    return list(dict.fromkeys((sign, rest) for sign, rest, *_ in read(clean(text))))
