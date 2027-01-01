# Rohra 1966: the Kachchhi of Mandvi

S. K. Rohra, *Descriptive analysis of Kachi*, PhD thesis, University of Poona (Deccan College), 1966. Scan: <https://archive.org/details/20240517_20240517_1933> (also Shodhganga 10603/152783 and 563354). PDF page = printed page + 24 up to p. 177, + 23 from p. 179, + 25 in the word list. The thesis describes the speech of the coast of Kutch (Mandvi, Mundra, Jakhau).

`words.tsv` has the word list, pp. 337–421, typed from the page images: 2,162 entries. The columns up to `Remark` are as printed, with misprints corrected and named in `Remark`; the columns after it say how an entry is read. `grammar.tsv` has the numerals, pronouns, postpositions and forms of “to be” that stand only in the chapters on grammar.

The list has every form of a word as an entry of its own. Only one is installed for each word: the direct singular of a noun, the masculine of an adjective, the infinitive of a verb or, where the list has none, its bare stem (tagged `stem`).

| Entries of the word list | |
|---|---:|
| printed | 2,162 |
| left out: inflected forms of a verb that has a base form in the list | 540 |
| left out: inflected forms of another word in the list | 182 |
| left out: the stem of a verb whose infinitive has an entry too | 42 |
| left out: words that stand in the list twice | 13 |
| left out: names of people and places | 12 |
| read | 1,373 |

- An inflected form is installed where the list has no base form (*ʊgndo* “he will rise”) or where the form is irregular (*pʊgo* “he reached” beside *pʊj* “reach”).
- `-` divides the parts of compounds (*rag-vɪdya*). The hyphens inside numerals are left out (*ektali* “forty-one”).
- Letters in brackets may be left out by the speaker: *ko(k)* is *kok* and *ko*. The bracket of *-(y)* in causative stems is left out.

## Transcription

The profile is `rohra-kachi`. `ə ɪ ʊ` are the short vowels, `a i u` the long ones, `ɛ ɔ` open e and o, `ɓ ɗ` the implosives ɓ and ᶑ, `ṅ` the velar nasal.

This dialect has only two implosives and no voiced aspirates: *gər* “house”, *goṛo* “horse”, *di* “daughter”. The thesis says that the northern dialect of Bani has four implosives, as in Sindhi.

`links.csv` holds the origins: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. Eleven words are marked as Gujarati because of their sounds: a voiceless stop after a nasal, where Kachchhi has a voiced one (*kaṇḍo* “thorn”), or *l* for the *r* or *ṛ* of inherited words.

```sh
make ingest SOURCE=20261231-rohra-kachi
```
