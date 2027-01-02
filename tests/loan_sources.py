"""The source words of loans in six books in Sindhi (test_sla_books_2027.py, test_gadap_2018.py) and in the gazetteers of
Balochistan (test_gazetteers_1907.py).

Each of their packages has a table ``loans.csv`` with the key of a word in the file of another source. The build drops
the link to a word that it does not find, without an error.
"""
import csv
from collections import defaultdict
from pathlib import Path

FORMS = Path(__file__).resolve().parents[1] / "data/other/forms"
# What the keys of a source begin with -> its files.
FILES = {
    "ali-kobayashi2024": ["20260813-ali-kobayashi-brahui"],
    "balochistan-gazetteers1907": ["20270102-balochistan-gazetteers"],
    "bashir": ["20260725-bashir-khowar"],
    "callewaert2009": ["20261231-callewaert-bhakti"],
    "cheung2007ediv": ["20261025-cheung-ediv"],
    "grainger1980sind": ["20261231-grainger-sind"],
    "grierson-lsi1928": ["20260813-grierson-lsi"],
    "ial2026swadesh": ["20270101-ial-swadesh"],
    "jukes1900jatki": ["20261231-jukes-jatki"],
    "keed2018": ["20260912-keed"],
    "kholosi": ["20220913-kholosi"],
    "mcgregor": ["20261231-mcgregor-hindi"],
    "mewaram1910": ["20261231-mewaram-sindhi"],
    "platts1884": ["20261231-platts-urdu", "20261231-platts-urdu-persoarabic"],
    "raverty1867": ["20261231-raverty-pashto"],
    "sen1971bengali": ["20261231-sen-bengali"],
    "sheth1923": ["20260914-sheth-sanskrit", "20261231-sheth-complex-sanskrit"],
    "singh": ["20261231-singh-panjabi"],
    "sircar1966ieg": ["20261231-sircar-ieg"],
    "steingass1892": ["20270101-steingass-persian"],
    "thalho2018": ["20270102-thalho-gadap"],
    "zoller2023": ["20260913-zoller-linguistic-data"],
}
LANGUAGES = {
    "Arabic": {"Ar", "Pers"}, "Balochi": {"Bal"}, "Brahui": {"Brahui"}, "English": {"Eng"}, "Hindi": {"H"}, "Panjabi": {"P"},
    "Pashto": {"Psht"}, "Persian": {"Pers", "LSI-PERSIAN"}, "Portuguese": {"Port"}, "Sanskrit": {"Sk"}, "Sindhi": {"S"}, "Siraiki": {"srk"}, "Urdu": {"H"},
}


def check(loans: list[dict]) -> None:
    """Every source word is a row, and one of the lender's language or itself a loan from it."""
    wanted = defaultdict(set)
    for loan in loans:
        wanted[loan["Source_Word"].split(":")[0]].add(loan["Source_Word"])
    found = {}
    for prefix, keys in wanted.items():
        for stem in FILES[prefix]:
            with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
                found.update({row[10]: row for row in csv.reader(stream) if len(row) > 10 and row[10] in keys})
    assert found.keys() == set().union(*wanted.values())
    for loan in loans:
        row, lender = found[loan["Source_Word"]], loan["Borrowed_From"].removesuffix("?")
        assert row[0] in LANGUAGES[lender] or f"loan:{lender}" in row[14].split(), loan
