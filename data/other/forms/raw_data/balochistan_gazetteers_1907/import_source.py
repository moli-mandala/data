#!/usr/bin/env python3
"""Install the words of four Gazetteers of Baluchistan, 1907. README.md says where they stand and how they are spelled.

    python3 data/other/forms/raw_data/balochistan_gazetteers_1907/import_source.py --install

words.tsv has one line for a word of one language: Page names the volumes and pages, Variety the places that have the
word, Printed the word as the book spells it. The other columns, links.csv and loans.csv are those of the books in
../sindhi_books_2027/sindhi_books.py. In loans.csv a source word can also be a Pashto word of these lists.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

import sindhi_books as books  # noqa: E402
import sindh_sources as shared  # noqa: E402

SCANS = {"II": "in.ernet.dli.2015.279670", "III": "in.ernet.dli.2015.279672", "VI": "in.ernet.dli.2015.22668",
         "VIII": "in.ernet.dli.2015.279673"}
PASHTO = ("Loralai", "Bori", "Duki", "Sanjawi", "Musa Khel", "Sibi", "Kohlu", "Sangan", "Shahrig", "Harnai", "Kowas")
VARIETIES = {
    "Lasi": ("lasi", ""),
    "Khetrani": ("khet", ""),
    "Jatki of Sibi": books.dialect("srk", "gazetteers-srk-sibi", "Sibi"),
    "Jatki of Kachhi": books.dialect("srk", "gazetteers-srk-kachhi", "Kachhi"),
    "Jatki of Nasirabad": books.dialect("S", "gazetteers-s-nasirabad", "Nasirabad"),
    "Waneci": ("wne", ""),
    "Brahui": ("Brahui", ""),
    "Balochi": ("Bal", ""),
    **{f"Pashto of {place}": books.dialect("Psht", f"gazetteers-psht-{place.lower().replace(' ', '-')}", place)
       for place in PASHTO},
}
# How the reasons in links.csv name a work before its page, and its key in cldf/sources.bib.
WORKS = {**shared.WORKS, "Mewaram,": "mewaram1910", "Singh,": "singh"}


def citation(source: str, pages: str) -> str:
    """``II 357; III 321, 336`` are two citations, one for each volume."""
    volumes = [place.split(" ", 1) for place in pages.split("; ")]
    return ";".join(f"{source}[vol. {volume}, {'pp.' if ',' in page else 'p.'} {page}]" for volume, page in volumes)


def prepare(here: Path, source: str, author: str, varieties: dict) -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for line in shared.tabbed(here / "words.tsv"):
        key = f"{source}:{line['Number']}"
        spoken = [varieties[name] for name in line["Variety"].split(", ")]
        (language,) = {language for language, _ in spoken}
        form = re.sub(r" \(.+\)$", "", line["Printed"]).lower()  # the lists begin every word with a capital
        rows.append(shared.row(
            language, form, line["Gloss"], citation(source, line["Page"]), key, notes=line["Note"],
            variant_of=line["Lemma"] and f"{source}:{line['Lemma']}",
            parents=[f"{source}:{number}" for number in line["Base"].split(", ") if number],
            tags=["multiword-expression" * (" " in form), *(tag for _, tag in spoken)]))
        audit.append({"record": key, "raw": " | ".join(line[name] for name in ("Page", "Variety", "Printed", "Gloss")),
                      "status": "ingested", "keys": [key]})
    return rows, audit


def link_source(item: list[str], reasons: dict[str, str], cited: dict[str, str]) -> str:
    """Who stands behind the links of a row: the published works that support it, then the Claude that made it."""
    _, entry, *_, source, _, _, key, variant_of, lender, parents, _ = item
    if variant_of:  # that two words are forms of one shows in the book
        return f"{source};{books.CLAUDE}"
    entry = entry or lender.removeprefix("id:")
    if not (entry or parents):
        return ""
    found = shared.link_source(entry, reasons.get(key, ""), books.CLAUDE, WORKS)
    return f"{cited[entry]};{found}" if cited.get(entry) else found


def main() -> list[list[str]]:
    cited = books.works()
    reasons = {link["Entry_Key"]: f"{link.get('Same_Word', '')}; {link['Why_Borrowed']}"
               for name in ("links.csv", "loans.csv") for link in shared.table(HERE / name)}
    return books.install(__doc__, HERE, stem="20270102-balochistan-gazetteers", source="balochistan-gazetteers1907",
                         author="", varieties=VARIETIES, seed=1907, prepare=prepare,
                         scan=" ".join(f"https://archive.org/details/{name}" for name in SCANS.values()),
                         link_source=lambda item: link_source(item, reasons, cited))


if __name__ == "__main__":
    main()
