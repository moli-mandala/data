"""Put a combining mark back on the letter that it belongs to.

Most survey lists were read from the text layer of a PDF. The readers (pdfplumber, pdfminer) sort the characters of a
line by their left edges, and a mark drawn under or over a narrow letter begins further to the right than the next
letter does. So printed t̪ʌɳɳi 'water' arrives as ``tʌ̪ ɳɳi``: the dental sign stands one letter too late, and behind a
wide letter the reader also puts a space, because the mark ends where that letter begins. In the two Kerala lists
(varghese-mathew2015idukki, varghese2015palakkad) this happened to every dental t: none of 2,300 kept its sign.

``restore`` undoes both steps for the marks whose place the phonetics decides:

* a mark behind a space, bracket or comma belongs to the letter before it (``mɛ ̃`` is mɛ̃, ``(kai)̯`` is (kai̯));
* the dental sign belongs to t, d, n, l, s, z or a flap, never to a vowel, h or k (``th̪ uɖu`` is t̪huɖu);
* a tilde over a consonant belongs to the vowel before it (``cɑd̃ i`` is cɑ̃di);
* the arch of a non-syllabic vowel belongs to a vowel, not to the consonant behind it (``kait̯ʃi`` is kai̯tʃi);
* the arch that the Rabha list draws over the ʃ of an affricate belongs to that ʃ (``tʃɑ̑ku`` is tʃ̑ɑku);
* with ``accents``, for a list that has no letters such as ś or ḱ: an acute accent or a breve over a consonant belongs to
  the vowel before it (``hɑŋ́ t͡ʃeŋ`` is hɑ́ŋt͡ʃeŋ), and the tie over ʃ or ʒ to the stop (``hɑdʒ͡ ɑn`` is hɑd͡ʒɑn);
* two other signs that some census tables use for the tilde stand before their vowel (``p͂a:c`` is pã:c).

The gap behind a mark that moved goes with it, except before the words named in ``words``, where the book has two words.
With ``gap_before_mark`` a space in front of a mark is the reader's too (``kut ̪t ̪ə`` is kut̪t̪ə). ``letters`` are those
that a list prints with a mark as letters of their own, such as ñ.

Some census tables also have a gap at the colon that marks a long vowel (``ba : p`` is ba:p), which ``gap_at_length``
closes, and the Tamil Nadu volume prints words letter by letter (``d o s t``); ``spaced`` names these words.

Importers call ``restore_form(list name, form)``; the settings of each list are in ``LISTS`` below. ``python
slipped_marks.py [--install] LIST…`` does the same for installed files whose original is not at hand.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

FORMS = Path(__file__).resolve().parents[1]

DENTAL, TILDE, ARCH, TIE = "\u032a", "\u0303", "\u032f", "\u0311"
ACCENTS, LIGATURE = frozenset("\u0301\u0306"), "\u0361"
CORONALS = set("tdnlszɾrɹʦʣθðʃʒ")
VOWELS = set("aeiouyæøœɐɑɒɔəɘɛɜɞɤɨɪɯɵʉʊʌʏıɩ" "ⁱᶦᵘᶸᵊ" "AEIOUƏǝͻ")   # the last row: how some surveys type them
BETWEEN = set("ʰʱhɦːˑᵊʔ")   # may stand between a letter and the sign that belongs to it
LETTER = re.compile(r"[^\W\d_]")
EARLY_TILDE = re.compile(f"[\u0342\u1dc9]([{''.join(sorted(VOWELS))}])")


def _is_letter(char: str) -> bool:
    return bool(char) and (bool(LETTER.match(char)) or char == "ː")


def _before(cells: list, index: int, wanted, skip=frozenset()) -> int | None:
    """The nearest earlier letter that ``wanted`` accepts, over the characters in ``skip``."""
    for k in range(index - 1, -1, -1):
        if wanted(cells[k][0]):
            return k
        if cells[k][0] not in skip:
            return None
    return None


def _host(cells: list, index: int, mark: str, accents: bool = False) -> int | None:
    """Where the mark at ``index`` belongs, or None where it can stay."""
    char = cells[index][0]
    if not _is_letter(char):
        return _before(cells, index, _is_letter, set(" ()[],.;/") | {"ː"})
    if mark == DENTAL:
        if char in "td":
            return None
        if char in CORONALS:
            # ts̪, tɾ̪ and tt̪r̪: the sign of a stop before it that has none of its own
            stop = index - 1
            bare = [k for k in (stop, stop - 1) if k >= 0 and all(cells[j][0] in "td" for j in range(k, index))
                    and DENTAL not in cells[k][1]]
            return stop if bare else None
        return _before(cells, index, lambda c: c in CORONALS, BETWEEN)
    if mark == TILDE and char not in VOWELS and char != "ː":
        earlier = _before(cells, index, lambda c: c in VOWELS, {"ː"})
        if earlier is None and index + 1 < len(cells) and cells[index + 1][0] in VOWELS:
            return index + 1
        return earlier
    if mark == TILDE and char == "ː":
        return _before(cells, index, lambda c: c in VOWELS)
    if mark == ARCH and char not in VOWELS:
        return _before(cells, index, lambda c: c in VOWELS)
    if mark == TIE and char not in "ʃʒ":
        return _before(cells, index, lambda c: c in "ʃʒ", VOWELS)
    if accents and mark in ACCENTS and char not in VOWELS:
        return _before(cells, index, lambda c: c in VOWELS, BETWEEN)
    if accents and mark == LIGATURE and char in "ʃʒ":
        return _before(cells, index, lambda c: c in "td")
    return None


def restore(form: str, *, words: frozenset = frozenset(), letters: frozenset = frozenset(),
            gap_before_mark: bool = False, accents: bool = False) -> str:
    """The form with its marks on their own letters and without the gaps that they left."""
    cells: list = []
    form = EARLY_TILDE.sub(rf"\1{TILDE}", unicodedata.normalize("NFC", form))
    for char in "".join(c if c in letters else unicodedata.normalize("NFD", c) for c in form):
        if unicodedata.combining(char):
            if not cells:
                cells.append(["", []])
            cells[-1][1].append(char)
        else:
            cells.append([char, []])
    left = set()     # letters from which a mark moved away: a gap behind them is the reader's
    gaps = set()     # spaces that carried a mark
    for index in range(len(cells) - 1, -1, -1):
        for mark in list(cells[index][1]):
            source = index
            while (target := _host(cells, source, mark, accents)) is not None:
                cells[source][1].remove(mark)
                (left if _is_letter(cells[source][0]) else gaps).add(source)
                # A letter that has the sign already passes its own on to the letter before: tt̪i̪ is t̪t̪i.
                passed_on = target - 1 if mark in cells[target][1] else None
                if passed_on is None:
                    cells[target][1].append(mark)
                elif mark == DENTAL and passed_on >= 0 and cells[passed_on][0] in CORONALS:
                    cells[passed_on][1].append(mark)
                if passed_on is not None or target > source:
                    break
                source = target
    out = []
    for index, (char, marks) in enumerate(cells):
        if char == " " and not marks and index + 1 < len(cells) and _is_letter(cells[index + 1][0]):
            if gap_before_mark and index in gaps:
                continue
            word = re.match(r"[^\s,;/()]+", "".join(c + "".join(m) for c, m in cells[index + 1:]))
            if index - 1 in left and unicodedata.normalize("NFC", word[0]) not in words:
                continue
        out.append(char + "".join(marks))
    return unicodedata.normalize("NFC", " ".join("".join(out).split()))


class Rules(NamedTuple):
    """How one list is read: see ``restore``. ``signs`` are characters that a font stores under a wrong number,
    ``readings`` forms that no rule can put right, ``spaced`` the right spelling of words with false gaps."""

    words: frozenset = frozenset()
    letters: frozenset = frozenset()
    gap_before_mark: bool = False
    signs: dict = {}
    readings: dict = {}
    spaced: tuple = ()
    gap_at_length: bool = False
    accents: bool = False


# Words of the Tamil Nadu volume that are printed letter by letter, or with a gap before their last letters.
TAMIL_NADU = (
    "muŋɡene", "oiriɡɡed", "muɾusuʋutu", "iluttutu", "Ɉaɾdoɾəiɡe", "iɾmaiʈolədu", "ɡuɳdu ma:di", "adelam", "ai",
    "ail", "dɔŋɡəɾ", "niddi", "restto", "siŋɡəit", "mɛnik", "ja:di", "uɲʧo", "nhəːn", "dɛɭko", "muɡudɔ", "bɛj",
    "nɛːndu", "bhɛnɖu", "ɾɛɡət", "bɔʈʈɔ", "səvlɔ", "ɡudɛ", "nhənnəjɔ", "ɡuɖɖɛ", "mɛddəl", "ʤhukku", "moːlunnəjɔ",
    "phəlʤəːtu", "dhɔŋɡəɾhiŋɡini", "bai", "dost", "daŋɡo", "mukko", "bəin", "baɡro", "nallo", "ɡərəm", "diʋo",
    "Ɉəltis", "ine", "maɳuske", "kai", "kon", "aijeai", "a:ʈu", "neɽɽi", "ni:la", "ʋejiʈ illa:ttai",
    "ɡo:luɳɖa:kkuɲcai", "ka:ɳiɲcai", "arijakaʈicuɭɭa:", "aɖukka", "teɽi", "eɻuntacinikiɲcai", "baikalicciʋi:ɲcai",
    "uɽa:kiliruntueɻuntikkuɲcai", "aɳɳa", "appa", "ɡaɳɖa:", "auvaija: aɳɳa tamma ma:ma:", "akka", "o:nʈu", "beʈʈu",
    "ɦeɳɳu de:ʋaru", "aʋane", "iɖattija: aɳɳa tamma ba:ʋa: ba:maita", "mukɡano:ʈa kaɳɳa:ʈi", "ʤori", "uddəmanəʋe",
    "eletʈɛ", "meijərkɛ", "atiɡe", "ba:ra", "koɭeana", "amɛ", "aʋaləkʊ", "pːɾʊŋdʰʊkɑːrʊ", "oppɑː", "ɱəɳəʃʊ", "bǝʃʊ",
    "kɔʈʈəjʃi", "ɔntʊɪllɑːttʊtʊ", "pɔllɑːttəpʊdʰdiː", "akka: taŋɡəijarʊ", "aɲcinaɖʊŋɡɔ:tu", "ʃiŋɡərəilla:tə:",
    "sattuilla:təmə:", "mocsɛ:nə:lɡo", "təla:kka:ɉi:", "vienaɟagaʈam porðu", "avaɭuʈaija",
)

LISTS = {
    "20220913-kvari": Rules(signs={"a͂": "ã"}),
    "20230521-rajasthani": Rules(),
    "20230522-bundeli": Rules(gap_before_mark=True),
    "20260813-kochila-tharu": Rules(gap_before_mark=True),
    "20260813-magar-2024": Rules(gap_before_mark=True),
    "20260813-pyangaun-newar": Rules(),
    "20260813-rabha": Rules(gap_before_mark=True),
    "20260826-sil-idukki": Rules(),
    "20260826-sil-koch": Rules(accents=True, readings={"t͡͡ʃotoŋ": "t͡ʃotoŋ", "d͡ʰʒoɾɑ": "d͡ʒʰoɾɑ"}),
    "20260826-sil-palakkad": Rules(words=frozenset({"oppʌ", "ʌʋɑ", "maʈi"})),
    "20260826-sil-tripura": Rules(words=frozenset({"bakləi̯ŋ"}), readings={"khana (dou̯ŋ0": "khana (dou̯ŋ)"}),
    "20260828-sil-bareli-pauri": Rules(words=frozenset({"gobi", "gobɦi", "t̪ho", "t̪hɛ"})),
    "20260828-sil-lahul": Rules(words=frozenset({"sẽŋ"}), readings={"ɐũ ɾ": "ɐũɾ"}),
    "20260828-sil-malvi": Rules(readings={"oɾʌt,beɾʌ̪": "oɾʌt̪,beɾʌ", "ʌ̪ɾwɑdʒɑ": "d̪ʌɾwɑdʒɑ"}),
    "20260828-sil-nimadi": Rules(),
    "20260911-census-bihar": Rules(gap_at_length=True, readings={
        "chAũRa:chõ uRa": "chAũRa:chõuRa", "bhõ kata": "bhõkata", "bhũ kuwa": "bhũkuwa",
        "cho:TApAha: RA": "cho:TApAha:RA", "sara: ph": "sara:ph", "bha: ta:": "bha:ta:", "na: Rike:r": "na:Rike:r",
        "kA: il": "kA:il", "pa: chu": "pa:chu", "pA: R": "pA:R", "mrdh u :r": "mrdhu:r", "duba Ra :": "dubaRa:",
        "pAh i ne :": "pAhine:", "ri :t u": "ri:tu", "hunAka :sAbkE": "hunAka: sAbkE",
        "hAmAra :sAb kE": "hAmAra: sAb kE", "S’:er": "S’e:r",
    }),
    "20260911-census-tamil-nadu": Rules(
        words=frozenset({"poɳɳʊ", "ke:ɾʊ"}), letters=frozenset("ñ"), gap_at_length=True, spaced=TAMIL_NADU),
    "20260911-census-uttar-pradesh": Rules(signs={"ῦ": "ũ"}),
    # The Kangri column writes a length mark as U+06E0, where its other words have a colon.
    "20260911-more-himachal": Rules(signs={"۠": ":", "ῖ": "ĩ"}, gap_at_length=True, readings={
        "sal : i": "sa:li", "sa : lehas": "sa:lehas", "letha: r": "letha:r", "na: r": "na:r", "sre: aL": "sre:aL",
        "cho: hana.": "cho:hana", ":nnoa": "nnoa", "ch:ar": "cha:r",
    }),
    "20260911-more-jharkhand": Rules(letters=frozenset("ñ"), gap_at_length=True, readings={
        "paıñ kh": "paı̃nkh", "saıñ j": "saı̃nj", "sara: ph": "sara:ph", "a: sge": "a:sge", "pA: R": "pA:R",
        # the letters are the labels of the feminine, masculine and common gender
        "F.M.C : bo:lo": "bo:lo",
    }, spaced=("piTna", "dekhaek")),
    "20260911-more-kisan": Rules(words=frozenset({"kubi"}), signs={"0": "o"}, readings={
        "tsəũ ra": "tsəũra", "tsʰəũ ra": "tsʰəũra", "bhəĩ sə": "bhəĩsə",
    }),
    "20260911-more-rajasthan": Rules(letters=frozenset("ñ"), gap_at_length=True, readings={
        "ra: nD": "ra:nD", "ana: rAs": "ana:rAs", "a: m": "a:m", "ca: l": "ca:l", "e: k": "e:k", "ca: r": "ca:r",
        "ca:Li: s": "ca:Li:s", "kho: lna": "kho:lna", "ima:nda: r": "ima:nda:r", "te: j": "te:j",
        "kAmjo: r": "kAmjo:r", "sa: m": "sa:m", "de: r": "de:r", "a: j": "a:j", "khĩ: cNo": "khĩ:cNo",
        "bi: jNo": "bi:jNo", "pũ: c": "pũ:c", "sa: ph kArna": "sa:ph kArna", "Andha: ro :": "Andha:ro:",
    }),
    "20260911-more-west-bengal": Rules(readings={"d̃t andro": "ãt andro"}),
}


def restore_form(name: str, form: str) -> str:
    """``form`` of the list ``name`` (the stem of its file) with its marks in place."""
    rules = LISTS[name]
    plain = " ".join(unicodedata.normalize("NFC", form).split())
    new = plain
    for wrong, right in rules.signs.items():
        new = new.replace(wrong, right)
    # An importer may pass a whole cell first and then each of its words, so a reading also counts with the gap closed.
    closed = (lambda text: re.sub(r"\s+:\s*", ":", text)) if rules.gap_at_length else str
    readings = {closed(wrong): right for wrong, right in rules.readings.items()}
    spaced = {"".join(word.split()): word for word in rules.spaced}
    new = (readings.get(closed(new)) or spaced.get("".join(new.split()))
           or restore(closed(new), words=rules.words, letters=rules.letters, gap_before_mark=rules.gap_before_mark,
                      accents=rules.accents))
    return form if new == plain else new


def repair(name: str) -> tuple[list[list[str]], list[tuple[str, str, str]]]:
    """The rows of an installed file with Form and Phonemic put right, and what changed in them."""
    with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    changes = []
    for row in rows:
        for column in (2, 5):
            if len(row) > column and row[column] and (new := restore_form(name, row[column])) != row[column]:
                if column == 2:
                    changes.append((row[column], new, row[3]))
                row[column] = new
    return rows, changes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lists", nargs="+", choices=sorted(LISTS), metavar="LIST")
    parser.add_argument("--install", action="store_true", help="write the files instead of listing the changes")
    args = parser.parse_args()
    for name in args.lists:
        rows, changes = repair(name)
        print(f"{name}: {len(changes)} of {len(rows)} forms")
        if args.install:
            path = FORMS / f"{name}.csv"
            ending = "\r\n" if path.read_bytes().endswith(b"\r\n") else "\n"
            with path.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, lineterminator=ending).writerows(rows)
        else:
            for old, new, gloss in changes:
                print(f"  {old}  >  {new}  {gloss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
