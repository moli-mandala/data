#!/usr/bin/env python3
"""Install the word lists of the Government of Odisha's 21 language courses of 2018.

Each course teaches one tribal language with the same 364 words and 370 sentences, in English, Odia and
the language.  ``items.csv`` has the words of this common list, with an English meaning made for Jambu from
the printed English and Odia; ``words/<citation key>.csv`` has what each course prints for them: the page,
the number of the item, the cell as printed, its single words where it holds more than one or a remark, and
the reason if it gives no row.  The files were made once from the PDFs (see README.md) and are now edited
by hand; everything else follows from them.

    uv run python data/other/forms/raw_data/odia_tribal_courses_2018/import_source.py --install
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026"), str(HERE.parent)]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402
from odia_tribal_2018.import_source import VOLUMES as DICTIONARIES, latin, pages, senses  # noqa: E402

STEM = "20270101-odia-tribal-courses"
SEED = 20181103
ITEM = ["item", "english", "odia", "gloss", "remark"]
WORD = ["page", "item", "word", "forms", "left_out", "remark"]

# citation key: (archive.org item in.gov.tribals.<number>, SHA-256 of its PDF, and the dictionary of the same series
# whose language and place the course shares, or its own language, dialect ID and dialect name).
COURSES = {
    "amanatya2018bhatricourse": (74099, "7d9bda7e0a11ad02d9fd9ad5d0ddd58853e58cbcc33cd1f487abd075bfb79602", ("Bhatri", "odisha2018-bhatri", "Bhatri (Nabarangpur 2018)")),
    "gamango2018saoracourse": (74100, "76d08b4e667bbecacb5ad61f75a6c8011963babe36ca40022d9290d0c9e3200d", "gamango2018saora"),
    "murmu2018santalicourse": (74101, "10b013b0b14923b4777eee2f19942c072b92e070880c98dec2cd8d3137d445f2", ("sa", "odisha2018-santali", "Santali (Mayurbhanj 2018)")),
    "oram2018sadricourse": (74102, "c68de74edadf3e548b280b88f9f4fd1a34a6a9b851e5083d45d1e5d4f7033e3a", "oram2018sadri"),
    "oram2018oraoncourse": (74103, "7a923074b7e16f670df87bcde665fac7b49eabdbb3a5099c0d16e6f9854a2e71", "kispatta2018oraon"),
    "munda2018mundacourse": (74104, "08d289b6c8e209c23300fbbc7176e94d4d7d6725c1200530e946bc60c1102c5e", "munda2018munda"),
    "wadaka2018kuvicourse": (74105, "2e5b43f9a267feff00d2bef147518ee68b6a3280e4c46b875f81e4ab910a2ea6", "hikaka2018kuvi"),
    "digal2018kuicourse": (74106, "d8b9fc2554b81fa7b626989b08816321fd236a7e6694fc780ea33b8218401a96", "naik2018kui"),
    "madakami2018koyacourse": (74107, "5cb7553ab441901acabb8ce459845d1d60491892045468d33f6c0910ef9e014f", "madkami2018koya"),
    "tappo2018kisancourse": (74109, "0cdafef2d30b961d9c2a18c9b86032d9be087a37836a470fecb59e368d03375d", "tappo2018kisan"),
    "naik2018khadiacourse": (74110, "40c23a16cde6073f6361ff41de3e2c9be92c254a81c1194d174709c4747df224", "naik2018khadia"),
    "juanga2018juangcourse": (74111, "d1bd4b3e985d72296872a1faec2eb8b21d0a0c8d7b5841f20ed45f3e8ba53731", "juanga2018juang"),
    "bandia2018hocourse": (74112, "e9ae3377108c4535d52c0202019df8dfe16d80f895753ff5d135e131bec47ef9", "bandia2018ho"),
    "gond2018gondicourse": (74113, "ded607b080da9be6a8591ac0d5d62f417a87e7a239670c500fbf957c46a7487f", "gond2018gondi"),
    "muduli2018gadabacourse": (74114, "98ca53dd610c502ab8e44951c1219ca66b32a9433670cb6fedfcf3749e2c7b41", "muduli2018gadaba"),
    "muduli2018didayicourse": (74115, "29d2d971b995505f5b80a53fbedb6480f6bce7611d20ad5c94f5afd9b9cb46ca", "muduli2018didayi"),
    "kirsani2018bondacourse": (74116, "5bef8e6982a025c5c21263129a9bbf4ce6a711aefb6abcc5b8bb5fbc85238b76", "majhi2018bonda"),
    "jagat2018bhunjiacourse": (74117, "6982e6ed2e8c7ea3e82225a993987e862cd301fe4ee7c9079c1a057dffaa775f", "jagat2018bhunjia"),
    "sardar2018bhumijcourse": (74118, "a95787ba0ac762a0c690f399119b44ab6285fe281fd2fda27eae80df72e02bdc", "sardar2018bhumij"),
    "bariha2018binjhalcourse": (74120, "e9d426b0d03de3604d878f547615e40a942a7449fab2e22ba82ed1eb915b7ab4", "bariha2018binjhal"),
    "naik2018bhuyancourse": (74121, "e2107a43bab28907ad4225e7cd23911b6d588d0da268569a8ae89ab2ec3fb01e", "naik2018bhuyan"),
}
SANTALI = "murmu2018santalicourse"  # the one course in a script of its own, Ol Chiki

OL_VOWELS = dict(zip("ᱚᱟᱤᱩᱮᱳ", "ɔaiueo"))
OL_CONSONANTS = dict(zip("ᱛᱜᱝᱞᱠᱡᱢᱣᱥᱦᱧᱨᱪᱫᱬᱭᱯᱰᱱᱲᱴᱵᱶ", "tgṅlkjmwshñrcdṇypḍnṛṭbṽ"))
CHECKED = dict(zip("ᱜᱡᱫᱵ", ["k’", "c’", "t’", "p’"]))
OL_ASPIRATE, OL_NASAL, OL_DOT, OL_NASAL_DOT, OL_VOICED = "ᱷᱸᱹᱺᱽ"
TILDE, DOT_BELOW = "\u0303", "\u0323"


def santali(word: str) -> str:
    """Ol Chiki letter by letter; ᱜ ᱡ ᱫ ᱵ are the checked k’ c’ t’ p’ where a vowel stands before and none behind."""
    out: list[str] = []
    for index, char in enumerate(word):
        before, behind = word[index - 1:index], word[index + 1:index + 2]
        if char in CHECKED and before and before in OL_VOWELS or char in CHECKED and before in (OL_NASAL, OL_DOT, OL_NASAL_DOT):
            voiced = behind and (behind in OL_VOWELS or behind in (OL_ASPIRATE, OL_VOICED))
            out.append(OL_CONSONANTS[char] if voiced else CHECKED[char])
        elif char in OL_CONSONANTS or char in OL_VOWELS:
            out.append(OL_CONSONANTS.get(char) or OL_VOWELS[char])
        elif char == OL_ASPIRATE:
            out.append("ʰ")
        elif char in (OL_NASAL, OL_DOT, OL_NASAL_DOT):
            out[-1] += {OL_NASAL: TILDE, OL_DOT: DOT_BELOW, OL_NASAL_DOT: DOT_BELOW + TILDE}[char]
        elif char in " -":
            out.append(char)
        elif char != OL_VOICED:
            raise ValueError(f"no rule for {char!r} in {word!r}")
    return unicodedata.normalize("NFC", "".join(out))


def table(path: Path, columns: list[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"{path.name}: expected the columns {columns}")
        return list(reader)


def split_forms(record: dict[str, str], gloss: str) -> list[tuple[str, str]]:
    """The words of a cell and their meanings: ``forms`` is ``word | word = its own meaning | …``."""
    pieces = (record["forms"] or record["word"]).split(" | ")
    return [(form, own or gloss) for form, _, own in (piece.partition(" = ") for piece in pieces)]


def variety(course: str) -> tuple[str, str, str]:
    """Language, dialect ID and dialect name of a course."""
    dictionary = COURSES[course][2]
    return DICTIONARIES[dictionary][2:5] if isinstance(dictionary, str) else dictionary


def prepare() -> tuple[list[list[str]], list[dict]]:
    items = {item["item"]: item for item in table(HERE / "items.csv", ITEM)}
    rows, audit = [], []
    for course in COURSES:
        language, dialect_id, dialect_name = variety(course)
        tags = [dialect_tag(language, dialect_id, dialect_name)] if dialect_id else []
        records = table(HERE / "words" / f"{course}.csv", WORD)
        places = [(int(record["page"]), int(record["item"])) for record in records]
        if places != sorted(places) or len({item for _, item in places}) != len(places):
            raise ValueError(f"{course}: items out of order or there twice")
        # one row for a word that the course gives again with the same meaning
        seen: dict[tuple[str, frozenset[str]], dict] = {}
        for record in records:
            item = items[record["item"]]
            place = f"{course}:p{record['page']}:{record['item']}"
            entry = {"record": place, "keys": [], "raw": {
                "english": item["english"], "odia": item["odia"], "gloss": item["gloss"],
                **{key: record[key] for key in ("word", "forms", "remark") if record[key]}}}
            audit.append(entry)
            if record["left_out"]:
                entry.update(status="excluded", reason=record["left_out"])
                continue
            for number, (native, gloss) in enumerate(split_forms(record, item["gloss"]), 1):
                form = (santali if course == SANTALI else latin)(native)
                same = seen.get((form, senses(gloss)))
                if same is None:
                    key = place + (f":v{number}" if number > 1 else "")
                    seen[form, senses(gloss)] = {"key": key, "form": form, "gloss": gloss, "native": native,
                                                 "odia": [item["odia"]], "pages": [int(record["page"])],
                                                 "remarks": [item["remark"], record["remark"]]}
                    entry["keys"].append(key)
                    continue
                for column, value in (("odia", item["odia"]), ("pages", int(record["page"])),
                                      ("remarks", item["remark"]), ("remarks", record["remark"])):
                    if value not in same[column]:
                        same[column].append(value)
                if same["key"] not in entry["keys"]:
                    entry.setdefault("merged_into", []).append(same["key"])
            entry["status"] = "ingested" if entry["keys"] else "merged"
            if not entry["keys"]:
                entry["reason"] = "same word and meaning as an earlier item of this course"
        for item in seen.values():
            notes = [f"Odia {', '.join(item['odia'])}", *filter(None, item["remarks"])]
            rows.append(row(language, item["form"], item["gloss"], f"{course}[{pages(item['pages'])}]", item["key"],
                            native=item["native"], notes="; ".join(notes), tags=tags))
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"items": {"records": sha256(HERE / "items.csv")}}
    for course, (number, digest, _) in COURSES.items():
        inputs[f"in.gov.tribals.{number}"] = {"pdf_sha256": digest, "records": sha256(HERE / "words" / f"{course}.csv")}
    summary = finish(STEM, HERE, "odia-tribal-courses", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
