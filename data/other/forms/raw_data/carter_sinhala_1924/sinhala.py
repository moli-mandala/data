"""Sinhala script: normalisation, transliteration and Carter's alphabetical order.

DSAL's own romanisation (``<hw1>``) breaks on conjuncts, so the roman form is made here from
the Sinhala letters. The letters used are the scholarly ones CDIAL prints for Sinhala
(``n̆g``, ``ṅ``, ``ch``); ``conversion/carter-sinhala.txt`` turns them into Jambu's display.
"""

from __future__ import annotations

import re
import unicodedata as ud

VIRAMA, ANUSVARA, VISARGA, ZWJ = "්", "ං", "ඃ", "\u200d"
JOINT = "·"  # Carter's raised dot between the parts of a word
VOWELS = dict(zip("අආඇඈඉඊඋඌඍඎඏඐඑඒඓඔඕඖ",
                  "a ā æ ǣ i ī u ū r̥ r̥̄ l̥ l̥̄ e ē ai o ō au".split()))
SIGNS = dict(zip("ාැෑිීුූෘෲෟෳෙේෛොෝෞ",
                 "ā æ ǣ i ī u ū r̥ r̥̄ l̥ l̥̄ e ē ai o ō au".split()))
CONSONANTS = dict(zip("කඛගඝඞඟචඡජඣඤඥඦටඨඩඪණඬතථදධනඳපඵබභමඹයරලවශෂසහළෆ", """
    k kh g gh ṅ n̆g c ch j jh ñ jñ n̆j ṭ ṭh ḍ ḍh ṇ n̆ḍ t th d dh n n̆d
    p ph b bh m m̆b y r l v ś ṣ s h ḷ f""".split()))
MARKS = {ANUSVARA: "ṃ", VISARGA: "ḥ"}
SINHALA = re.compile("[\u0d80-\u0dff]")
# the first of two like consonants after r; not in dhūrta-tāva, mūrta-tva, svarga-gata, tarka-karanavā, pūrva-vat
DOUBLED = (rf"(?:ත(?=[තථ])|ග(?=ඝ|ග(?!ත))|ක(?=කි(?!ර))|ද(?=[දධ])|බ(?=[බභ])|ච(?=[චඡ])|ජ(?=[ජඣ])|([ණමපවශ])(?=\3))"
           rf"(?!.{VIRAMA}(?!{ZWJ}ය))")
# Letters that Carter's printer joined into one sign and DSAL typed as another letter, or without the join. Only
# in these stems, since the letters typed are right in other words (ලුහුඬු, පාඨ, ලක්ෂණ); a pair of like words is an exception.
JOINED = dict(pair.split(">") for pair in """
    සිඬ>සිද්ධ විරුඬ>විරුද්ධ නිරුඬ>නිරුද්ධ ප·රුඬ>ප·රුද්ධ ශුඬ>ශුද්ධ ශූඬ>ශුද්ධ වෘඬ>වෘද්ධ යුඬ>යුද්ධ සෘඬ>ඍද්ධ ඍඬ>ඍද්ධ සෘධි>ඍද්ධි සෘධී>ඍද්ධී ඍධි>ඍද්ධි ශ්‍රඬ>ශ්‍රද්ධ බුඬ>බුද්ධ බඬ>බද්ධ
    න්නඬ>න්නද්ධ ථඬ>ථද්ධ මිඬය>මිද්ධය නමිඬ>නමිද්ධ ගිඬ>ගිද්ධ යෝඬ>යෝද්ධ බෝඬ>බෝද්ධ භිඬ්‍ය>භිද්ධ්‍ය උඬෘ>උද්ධෘ ෝඬෘ>ෝද්ධෘ ෘඬෘ>ෘද්ධෘ
    නුඬෘ>නුද්ධෘ නුඬත>නුද්ධත මුඬත>මුද්ධත උඬච්ච>උද්ධච්ච උඬත>උද්ධත උඬුමා>උද්ධුමා සඬේ>සද්ධේ තඬිත>තද්ධිත ර්‍ඬව>ර්‍ද්ධ්ව ර්‍ඨව>ර්‍ද්ධ්ව
    ූර්‍ධව>ූර්‍ධ්ව ෝර්‍ධව>ෝර්‍ධ්ව ඌර්‍ධව>ඌර්‍ධ්ව ුර්‍ධව>ුර්‍ධ්ව ර්‍ඬ>ර්‍ද්ධ සඬග>සඞ්ග
    කොඨා>කොට්ඨා පඨාන>පට්ඨාන පතිඨා>පතිට්ඨා මුඨාන>මුට්ඨාන ්‍යුඨාන>්‍යුට්ඨාන දිඨි>දිට්ඨි දිඨී>දිට්ඨි කනිඨ>කනිට්ඨ අඨ>අට්ඨ හෙඨා>හෙට්ඨා
    චේඡ්ද>ච්ඡේද චේඡේ>ච්ඡේ චෙඡ්ද>ච්ඡෙද චේඡ>ච්ඡේ චෙඡ>ච්ඡෙ චඡ>ච්ඡ ජඣ>ජ්ඣ කෙඛ්>ක්ඛේ කඛ>ක්ඛ ගඝ>ග්ඝ
    සූක්ෂම>සූක්ෂ්ම සෞක්ෂම>සෞක්ෂ්ම ලක්ෂමණ>ලක්ෂ්මණ ලක්ෂමි>ලක්ෂ්මි ලක්ෂමී>ලක්ෂ්මී ලක්ෂමන්>ලක්ෂ්මන් ්‍යක්ෂම>්‍යක්ෂම යක්ෂම>යක්ෂ්ම ජක්ෂම>ජක්ෂ්ම පක්ෂම>පක්ෂ්ම
    රතීක්ෂණ>රතීක්ෂණ තිතික්ෂණ>තිතික්ෂණ තීක්ෂණ>තීක්ෂ්ණ තික්ෂණ>තික්ෂ්ණ ෂඨ>ෂ්ඨ ණඨ>ණ්ඨ ණඩ>ණ්ඩ පාර්‍ශව>පාර්‍ශ්ව
    ශෙල්ෂම>ශ්ලේෂ්ම ශෙල්ෂ>ශ්ලේෂ ශේල්ෂ>ශ්ලේෂ කෙල්ශ>ක්ලේශ කේල්ශ>ක්ලේශ සෙන්හ>ස්නේහ කේෂ්ප>ක්ෂේප කේෂ්ම>ක්ෂේම කේෂ්ත>ක්ෂේත
    වීශෙව්ශ්ව>විශ්වේශ්ව ශෙව්ත>ශ්වේත අනෙව්ෂ>අන්වේෂ උනේම්ෂ>උන්මේෂ පාශර්‍ව>පාර්‍ශ්ව""".split())
_JOINED = re.compile("|".join(map(re.escape, JOINED)))
# -ඝ්න "destroying", which DSAL types like ඝන "thick"
_DESTROYING = re.compile("((?:^|[^අ-ෆ]|අ|සං·?)(?:නි|වි)·?|(?:අර්‍ශෝ|අශ්මරී|කච්ඡු|කාස|කුෂ්ඨ|කෘත|කෘමි|ගුල්ම|ජ්වර|දද්‍රු|ධර්‍ම|"
                         "පිත්ත|ප්ලීහ|භූත|භ්‍රූණ|මද|රක්ෂෝ|රාජ|වාත|වායු|විස|විෂ|විසර්‍ප|ව්‍රණ|ශ්ලේෂ්ම|ශ්විත්‍ර|සාරණික|[ශස]ෝ[ඵථ])·?)ඝ(?=න)")


def nfc(text: str) -> str:
    return ud.normalize("NFC", text)


def clean(text: str) -> str:
    """Repairs that hold everywhere in DSAL's text, whatever the word.

    * ``්‍රැ`` is always printed ``්‍රු``: DSAL types the u-sign of ``ru`` as the æ-sign.
    * ``ඦ`` stands for the printed ligature ñj, not for prenasalised n̆j.
    * the au-letter ``ඖ`` is typed ``ඹෟ`` or ``ඔෟ``.
    * DSAL joins some consonants and leaves the same ones apart elsewhere (අක්‍ෂර, අක්ෂර).
      ZWJ is kept only in ``්‍ය``, ``්‍ර`` and ``ර්‍`` + consonant, and never added.
    * a consonant doubled after r is printed without the join, since the r-sign stands on it, and typed so
      (වර්‍ණණ for varṇṇa); ``ඤ`` before another palatal lacks the virama now and then.
    * the signs for ddh, ṭṭh, cch, kṣm and kṣṇ are typed as other letters or without the join (``JOINED``).
    * the letter ඍ and the letters සෘ look alike in the book and are typed for each other (``ග්‍රීෂ්ම·සෘතුව`` for
      grīṣma·r̥tuva, ``ස්වඍ`` for svasr̥): the stems r̥ṣi, r̥tu, r̥ddhi, r̥ju, r̥g- and nirr̥ti get ඍ, sr̥ṣṭa and svasr̥ get සෘ.
    """
    text = nfc(text).replace("\u00a0", " ").replace("\u00ad", "").replace("\u200c", "")
    text = text.replace("ඹෟ", "ඖ").replace("ඔෟ", "ඖ").replace("ඦ", "ඤ්ජ")
    text = re.sub(ZWJ + "+", ZWJ, text)
    text = re.sub(f"(?<!{VIRAMA}){ZWJ}", "", text)
    text = re.sub(f"(?<!ර){VIRAMA}{ZWJ}(?![රය])|(?<=ර){VIRAMA}{ZWJ}(?![ක-ෆ])", VIRAMA, text)
    text = nfc(text)  # ේ typed as ෙ and ් with a joiner between them
    text = text.replace(f"{VIRAMA}{ZWJ}රැ", f"{VIRAMA}{ZWJ}රු").replace(f"{VIRAMA}{ZWJ}රෑ", f"{VIRAMA}{ZWJ}රූ")
    text = re.sub(f"(ර{VIRAMA}{ZWJ}?)({DOUBLED})", rf"\1\2{VIRAMA}", text)
    text = re.sub(f"(ධූර{VIRAMA}{ZWJ}?ත|පූර{VIRAMA}{ZWJ}?ව){VIRAMA}(?=තාව|ව)", r"\1", text)
    text = re.sub(f"ඤ(?=[ඤචඡජ](?!{VIRAMA}))", f"ඤ{VIRAMA}", text)
    text = _JOINED.sub(lambda match: JOINED[match.group()], text)
    text = re.sub("සෘ(?=ෂ[ිී]|තු|ද්ධ|ග්|ජු)", "ඍ", text)
    text = text.replace("ඍෂ්ට", "සෘෂ්ට").replace("ස්වඍ", "ස්වසෘ").replace("නෛර්\u200dසෘ", "නෛර්ඍ").replace("නෛඪෘ", "නෛර්ඍ")
    return _DESTROYING.sub(rf"\1ඝ{VIRAMA}", text)


def native(text: str) -> str:
    """The word as Sinhala is normally written: solid, without Carter's raised dots."""
    return re.sub(r"\s+", " ", text.replace(JOINT, "")).strip()


def romanise(text: str) -> str:
    """Scholarly roman, letter by letter. A stop before h gets a joint (අත්හරිනවා at·harinavā), since th is ථ."""
    if text[:1] in SIGNS or text[:1] == VIRAMA:
        return text  # Carter speaks of the vowel sign itself
    text = re.sub(f"(?<=[කගචජටඩතදපබ]{VIRAMA})(?=හ)", JOINT, text)
    out: list[str] = []
    pending = False  # a consonant whose inherent a has not been written yet
    for ch in nfc(text):
        if ch == ZWJ:
            continue
        if ch in CONSONANTS:
            if pending:
                out.append("a")
            out.append(CONSONANTS[ch])
            pending = True
        elif ch in SIGNS or ch == VIRAMA:
            out.append(SIGNS.get(ch, "") if pending else "\ufffd")
            pending = False
        else:
            if pending:
                out.append("a")
                pending = False
            out.append(VOWELS.get(ch) or MARKS.get(ch) or ch)
    if pending:
        out.append("a")
    return nfc("".join(out))


_ORDER_C = "කඛගඝඞඟචඡජඣඤඥඦටඨඩඪණඬතථදධනඳපඵබභමඹයරලවශෂසහළෆ"
_ORDER_S = "ාැෑිීුූෘෲෟෳෙේෛොෝෞ"
_ORDER_V = "අආඇඈඉඊඋඌඍඎඏඐඑඒඓඔඕඖ"


def order_key(text: str) -> tuple[int, ...]:
    """Carter's alphabetical order: vowels, then consonants; bare consonant after all vowels. ං before a stop stands
    where the nasal of that class would (his note on p. 9)."""
    key: list[int] = []
    after_consonant = False
    text = nfc(text).replace(ZWJ, "")
    for stops, nasal in ("කඛගඝ", "ඞ"), ("චඡජඣ", "ඤ"), ("ටඨඩඪ", "ණ"), ("තථදධ", "න"), ("පඵබභ", "ම"):
        text = re.sub(f"{ANUSVARA}(?=[{stops}])", nasal + VIRAMA, text)
    for ch in text:
        if ch in _ORDER_C:
            if after_consonant:
                key.append(100)
            key.append(300 + _ORDER_C.index(ch))
            after_consonant = True
        elif ch in _ORDER_S:
            key.append(101 + _ORDER_S.index(ch))
            after_consonant = False
        elif ch == VIRAMA:
            key.append(200)
            after_consonant = False
        elif ch in _ORDER_V or ch in MARKS:
            if after_consonant:
                key.append(100)
            key.append(100 + _ORDER_V.index(ch) if ch in _ORDER_V else 20 + (ch == VISARGA))
            after_consonant = False
    if after_consonant:
        key.append(100)
    return tuple(key)


def loose(text: str) -> str:
    """Spelling key for finding a cross-reference: ignores joints, spaces, length and aspiration."""
    text = nfc(text)
    for a, b in (("ණ", "න"), ("ළ", "ල"), ("ශ", "ස"), ("ෂ", "ස"), ("ී", "ි"), ("ූ", "ු"), ("ේ", "ෙ"),
                 ("ෝ", "ො"), ("ෑ", "ැ"), ("ඛ", "ක"), ("ඝ", "ග"), ("ඡ", "ච"), ("ඣ", "ජ"), ("ඨ", "ට"),
                 ("ඪ", "ඩ"), ("ථ", "ත"), ("ධ", "ද"), ("ඵ", "ප"), ("භ", "බ")):
        text = text.replace(a, b)
    return re.sub(f"[^{SINHALA.pattern[1:-1]}]", "", text)
