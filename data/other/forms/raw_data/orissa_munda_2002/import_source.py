#!/usr/bin/env python3
"""Install the eleven Munda word lists of the 2002 *Linguistic Survey of India: Orissa*.

``keyed/<list>.txt`` holds every cell exactly as printed (one ``item form`` line per prompt, in the
survey's ASCII notation).  The lists were keyed from the page images; ten of them were then
compared cell by cell with SEAlang's copy (``sealang-comparison.json``), which merges the printed
``y`` and ``j``.  Parengi is not on SEAlang and was read twice.

    python3 data/other/forms/raw_data/orissa_munda_2002/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256, split_top_level  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-orissa-munda"
SCAN_SHA256 = "93620cdb9ae81dfeff5182d3f7f7a36bcf8872e53a149fe7b71b9be1ec2b7ea2"
SCAN_URL = ("https://archive.org/download/PARI.linguistic-survey-of-india---orissa/"
            "linguistic-survey-of-india---orissa.pdf")
SEED = 20020250

# list: (citation key, language, dialect id, dialect name, ((printed page, last item), ...))
LISTS = {
    "bhumij": ("suresh2002bhumij", "mu", "orissa_bhumij", "Bhumij", ((267, 87), (268, 182), (269, 250))),
    "bonda": ("gopalakrishnan2002bonda", "re", "orissa_bonda", "Bonda", ((279, 89), (280, 185), (281, 250))),
    "didei": ("vedamanickam2002didei", "gt", "orissa_didei", "Didei", ((295, 87), (296, 183), (297, 250))),
    "gutob": ("mukherjee2002gadaba", "gu", "orissa_gutob", "Gutob", ((311, 87), (312, 183), (313, 250))),
    "ho": ("suresh2002ho", "ho", "orissa_ho", "Ho", ((331, 87), (332, 183), (333, 250))),
    "juang": ("rajendran2002juang", "ju", "orissa_juang", "Juang", ((366, 87), (367, 183), (368, 250))),
    "kharia": ("rajendran2002kharia", "kh", "orissa_kharia", "Kharia", ((394, 87), (395, 183), (396, 250))),
    "mundari": ("suresh2002mundari", "mu", "orissa_mundari", "Mundari", ((415, 87), (416, 183), (417, 250))),
    "parengi": ("senkuttuvan2002parengi", "go", "orissa_parengi", "Parengi", ((437, 87), (438, 183), (439, 250))),
    "santali": ("suresh2002santali", "sa", "orissa_santali", "Santali", ((452, 87), (453, 183), (454, 250))),
    "savara": ("anand2002savara", "so", "orissa_savara", "Savara", ((471, 87), (472, 183), (473, 250))),
}

# Cells whose brackets or labels carry more than plain alternants: (form, gloss, tags).
CELLS = {
    ("bhumij", 87): [("mu:", "nose", ()), ("mu:n", "nose", ())],
    ("bhumij", 93): [("illi:", "liquor", ()), ("arki", "liquor (rice)", ())],
    ("bonda", 51): [("kumkum", "cock (peacock)", ())],
    ("bonda", 104): [("kũ i Dak", "well (water)", ())],
    ("didei", 28): [("ba", "father", ())],
    ("didei", 185): [("i?tura", "few", ())],
    ("gutob", 42): [("bu", "elder sister-in-law", ()), ("kimigai", "younger sister-in-law", ())],
    ("ho", 25): [("da:da:", "brother", ()), ("uNDi", "younger brother", ())],
    ("ho", 41): [("nana:", "sister", ()), ("ajiM", "elder sister", ())],
    ("ho", 214): [("ta:ynamte", "afterwards", ())],
    ("juang", 25): [("kanya", "elder brother", ()), ("bOkO", "younger brother", ())],
    ("juang", 36): [("aji", "maternal uncle's daughter (elder)", ()),
                    ("bOkOrai", "maternal uncle's daughter (younger)", ())],
    ("juang", 41): [("aji", "elder sister", ()), ("bOkOrai", "younger sister", ())],
    ("juang", 241): [("arOki", "they", ("pl",)), ("arOkia", "they", ("du",))],
    ("juang", 245): [("niM'", "we", ("pl",)), ("niM'ba", "we", ("du",))],
    # "~" is the volume's sign for free variation (p. 336 "[nũa] ~ [nua]")
    ("kharia", 6): [("lo?kha", "earth", ()), ("dunia", "earth", ())],
    ("kharia", 232): [("iM'a?", "my", ())],
    ("kharia", 241): [("ukiyAr", "they", ())],
    ("parengi", 25): [("jupsakka", "elder brother", ()), ("asursakka", "younger brother", ())],
    ("santali", 39): [("dã:ch ku:ri gidura", "niece", ())],
    ("savara", 10): [("kanriM", "forest", ()), ("tula:b", "forest", ())],
    ("savara", 13): [("a:Mka:i", "moon", ()), ("AMgajan", "moon", ())],
}
# Prompts printed differently in one list, and what the installed gloss does about it.
PROMPTS = {
    ("bonda", 19): ("wing", "wing"),
    ("bonda", 131): ("hat", "hat"),
    ("didei", 131): ("hat", "hat"),
    ("gutob", 131): ("hat", "hat"),
    ("savara", 131): ("hat", "hat"),
    ("kharia", 36): ("maternal uncle's wife", "maternal uncle's wife"),
}
# Misprinted prompts whose response shows the intended sense; the row says so and stays uncertain.
MISPRINTS = {
    ("kharia", 131): ("hat", "hot"),
    ("kharia", 188): ("hand", "hard"),
    ("ho", 188): ("hand", "hard"),
}
# "wing" is printed for "wind" (item 19) and "brow" for "brown" (item 128); the response repeats
# the list's own "air" word or a colour word, so the ordinary prompt is kept without comment.
PRINTED_ONLY = {
    **{(name, 19): "wing" for name in ("bhumij", "gutob", "juang", "mundari", "parengi")},
    ("didei", 128): "brow", ("kharia", 128): "brow", ("mundari", 219): "tor",
}
# Alternants that are one word in two shapes; other alternants are separate answers.
SAME_WORD = {
    ("bhumij", 87), ("bonda", 52), ("didei", 219), ("ho", 16), ("ho", 132), ("juang", 32),
    ("juang", 33), ("juang", 193), ("parengi", 221),
}
# A word-initial capital that the notation reads as a nasal but may be sentence case.
CAPITAL_NOTE = "The initial capital may be sentence case rather than the survey's nasal letter."
CAPITALS = {("bonda", 250), ("didei", 221), ("didei", 222), ("ho", 135), ("juang", 216)}


def load(name: str) -> dict[int, str]:
    cells = {}
    for line in (HERE / "keyed" / f"{name}.txt").read_text(encoding="utf-8").splitlines():
        number, _, form = line.partition(" ")
        cells[int(number)] = form.strip()
    if sorted(cells) != list(range(1, 251)):
        raise ValueError(f"{name}: expected items 1-250")
    return cells


def prepare() -> tuple[list[list[str]], list[dict]]:
    prompts = {}
    for line in (HERE / "prompts.txt").read_text(encoding="utf-8").splitlines():
        number, _, gloss = line.partition(" ")
        prompts[int(number)] = gloss
    rows, audit = [], []
    for name, (citation, language, dialect_id, dialect_name, pages) in LISTS.items():
        tag = dialect_tag(language, dialect_id, f"{dialect_name} (Orissa 2002)")
        seen: dict[tuple[str, str], tuple[list[str], list[int]]] = {}
        for item, printed in load(name).items():
            page = next(number for number, last in pages if item <= last)
            printed_prompt = (PROMPTS.get((name, item)) or MISPRINTS.get((name, item)) or
                              (PRINTED_ONLY.get((name, item), prompts[item]),))[0]
            entry = {"record": f"{name}:{item}", "raw": {"item": item, "page": page,
                     "prompt": printed_prompt, "form": printed}, "keys": []}
            audit.append(entry)
            if not printed:
                entry.update(status="excluded", reason="no response printed")
                continue
            gloss = prompts[item]
            notes, tags = "", [tag]
            if (name, item) in PROMPTS:
                gloss = PROMPTS[name, item][1]
            elif (name, item) in MISPRINTS:
                wrong, gloss = MISPRINTS[name, item]
                notes = f"The prompt is printed as “{wrong}”; the response shows “{gloss}” was meant."
                tags.append("uncertain")
            if (name, item) in CELLS:
                parts = CELLS[name, item]
                if printed != parts[0][0]:
                    notes = f"Printed “{printed}”." if "(" in printed or "~" in printed else notes
            else:
                parts = [(form, gloss, ()) for form in split_top_level(printed, "/,")]
            first = ""
            statuses = []
            for index, (form, part_gloss, extra) in enumerate(parts, 1):
                if (form, part_gloss) in seen:
                    # The survey repeats four prompts; one row keeps both item numbers.
                    kept, items = seen[form, part_gloss]
                    if item not in items:
                        items.append(item)
                        kept[7] = f"{citation}[{locator(pages, items)}]"
                    entry.setdefault("merged_into", []).append(kept[10])
                    first = first or kept[10]
                    statuses.append("merged")
                    continue
                key = f"orissa-munda-2002:{name}:{item}" + (f":v{index}" if index > 1 else "")
                doubtful = (name, item) in CAPITALS and form[0] in "MN"
                new = row(language, form, part_gloss, f"{citation}[{locator(pages, [item])}]", key,
                          notes=CAPITAL_NOTE if doubtful else notes,
                          variant_of=first if index > 1 and (name, item) in SAME_WORD else "",
                          tags=[*tags, *extra, "uncertain" if doubtful else ""])
                first = first or key
                rows.append(new)
                seen[form, part_gloss] = (new, [item])
                entry["keys"].append(key)
                statuses.append("ingested")
            entry["status"] = "ingested" if "ingested" in statuses else "merged"
            if entry["status"] == "merged":
                entry["reason"] = "same form and sense as an earlier prompt of this list"
    return rows, audit


def locator(pages, items: list[int]) -> str:
    printed = list(dict.fromkeys(next(number for number, last in pages if item <= last)
                                 for item in items))
    return (f"p{'p' if len(printed) > 1 else ''}. {', '.join(map(str, printed))}, "
            f"item{'s' if len(items) > 1 else ''} {', '.join(map(str, items))}")


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": {"url": SCAN_URL, "sha256": SCAN_SHA256, "retrieved": "2026-12-31"},
              "prompts.txt": sha256(HERE / "prompts.txt"),
              **{f"keyed/{name}.txt": sha256(HERE / "keyed" / f"{name}.txt") for name in LISTS}}
    summary = finish(STEM, HERE, "orissa-munda", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
