# Origins of the Nihali words

`words.tsv` holds one line for each of the 3,217 Nihali words of six sources (Mundlay 1996, Nagaraja
2014, Bhattacharya 1957, Konow 1906, Varghese Kumar 2015 and Mohan 2018) with all its 5,196 records
and one origin. It was made on 2026-12-31 from what the sources and the editors of *The Nihali
database* say about a word, looked up in Jambu, Platts's Urdu and Molesworth's Marathi dictionary, and
read line by line by Claude Opus 5.6. To correct an origin, change its line and run

    python3 data/other/forms/raw_data/nihali_links_2026/build_links.py --install

which writes the links of the six sources (`data/other/forms/etymologies/`), the donor records
(`data/other/params/20260901-nihali-provisional.csv`) and the labels `loanword` and `uncertain`.

| Column | Content |
|---|---|
| Form, Gloss | the word as its main record has it |
| Records | the `Entry_Key`s of its records, the main one first |
| Origin | `loan`; `uncertain loan` (form or meaning is not close enough to be sure); `partly borrowed` (a phrase or compound of which the donor covers only one word; no link); `unknown` |
| Basis | who names the donor: the source names the `word`; it names only the `language`; or the donor was proposed in `Jambu` from form and meaning |
| Donor_Language, Donor, Donor_Form, Donor_Gloss | the donor: an entry or word of the database by its ID, a word of Molesworth's or Platts's dictionary by its key, or `new:…` for a word that no source in Jambu has |

| Origin | Words |
|---|---:|
| Korku, Hindi, Marathi or another loan | 1,429 |
| uncertain loan | 336 |
| partly borrowed | 162 |
| unknown | 1,290 |

A loan leads to the nearest word that can be named, mostly Korku, Marathi or Hindi, and not to that
word's own origin: Jambu follows the chain from there. Two sound correspondences helped with the
Marathi and Hindi loans: Marathi *ḷ* and *ḍ* stand as Nihali *r*, and *ch* as *s*.

The table replaces the links of an automatic study of September 2026
(`nihali_provisional_etymologies.py`, results in `data/other/analysis/nihali-provisional/`). That study
had made 2,743 records of its own, 1,114 of them copies of Nihali words that served as their parents.
`data/other/form_aliases/20261231-nihali-provisional.csv` leads their old addresses to the real words.
