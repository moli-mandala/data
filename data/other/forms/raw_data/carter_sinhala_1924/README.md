# Carter's Sinhalese–English dictionary (1924)

Charles Carter, *A Sinhalese–English Dictionary* (Colombo: Baptist Missionary Society, 1924; 806 pages). Citation key
`carter1924`. The decisions and checks are in the [review](../../../../../source_checklists/20261231-carter-sinhala-review.md).

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/carter/>, copied on 31 December 2026 and used with permission via the SARVA
  project. `audit.jsonl.gz` has the text of every article as DSAL gives it; the site's pages are not in this repository.
- **Print:** DSAL's page images, `https://dsal.uchicago.edu/dictionaries/carter/jpg/<three-digit page>.jpg`. No other scan or
  text of the book was found online.
- **Included:** the whole book, the dictionary (pp. 1–733) and its appendix of plant names (pp. 734–806).
- **Excluded:** the preface, which was read for the labels and the letter order.

## Files

| file | what it is |
|---|---|
| `import_carter.py` | makes `../../20261231-carter-sinhala.csv`, `audit.jsonl.gz` and `report.json` |
| `carter_text.py` | DSAL's text as articles, with the corrections applied |
| `carter_parse.py` | splits an article into headwords, labels, meaning, etymology, inflected forms and references |
| `sinhala.py` | transliteration from the Sinhala letters, and the spellings that DSAL always types wrongly |
| `page-259.tsv` | the 71 articles of page 259, which DSAL's text lacks, typed from the page image |
| `spellings.tsv` | 9,561 words that DSAL types differently from the printed page, with the evidence for each |
| `repairs.tsv` | 805 other repairs: articles split, joined or mended, headings written out in full, word classes |
| `references.tsv` | 253 references to another article for which a rule did not find the right one |
| `cdial-links.tsv` | 845 Sinhala words of CDIAL that were matched with Carter's article by hand |
| `turner-loans.tsv` | 218 words that Turner calls loans, with his remark |
| `pages.tsv` | checksum and number of articles of each page of DSAL |
| `audit.jsonl.gz` | every article: DSAL's text, the corrected text, the words of CDIAL it was compared with and what became of it |
| `report.json` | the counts quoted here |
| `sample.tsv` | the 120 random articles that were compared with the page images |

```sh
make ingest SOURCE=20261231-carter-sinhala   # or import_carter.py --install; without --install it writes to tmp/carter1924/
```

The audit holds DSAL's text, so nothing has to be downloaded. `import_carter.py --pages DIR` starts from saved pages instead.

The audit also holds the words of CDIAL, so that a change of `data/cdial/cdial.csv` does not change these rows. When a
heading or a meaning is corrected, the importer asks for `--cdial`, which compares all articles with the table as it is then:

```sh
import_carter.py --cdial --install
```

## What is installed

| | |
|---|---:|
| Articles, after the repairs | 56,937 |
| … installed | 56,825 |
| … a reference without a meaning and without one clear target; audit only | 29 |
| … held twice by DSAL (page 278 repeats its first 67); audit only | 67 |
| … only the rest of the article before it | 16 |
| **Rows** | **63,640** |
| … for a further spelling in the same heading (`…:variant:2`) | 6,815 |
| … that Carter calls a form or misspelling of another headword (`Variant_Of_Key`) | 1,559 |
| … that he derives from another headword (`Derivation_Parent_Keys`) | 827 |
| … inherited, linked to CDIAL | 2,945 |
| … borrowed, linked to CDIAL | 221 |
| … tagged as loanwords, with or without a link | 1,086 |

## How an article is read

- **Headings with several words** give a row for each; the others are variants of the first (`…:variant:2`).
- **Form** is transliterated from the Sinhala letters. DSAL's own romanisation breaks on joined consonants and is not used.
  Carter's raised dot between the parts of a word becomes a hyphen; **Native** is the word without it.
- **Gloss** is the English meaning, with abbreviations written out. Carter ends most senses with Sinhala synonyms. They are
  not meanings of the headword in English, so only the audit has them.
- **Tags** hold the word class, `loanword` and the lending language.
- **Notes** hold the inflected forms that he prints (past tense, verbal noun, plural), *see* references and remarks on usage.
- **Etymology** holds what he says about the origin, with the parts of a compound.
- “See X”, “the same”, “as above” and the like take the meaning of the article they name.
- In the appendix the botanical family is in the audit only.

## Links to CDIAL

An article is linked in three cases only:

1. CDIAL quotes the same Sinhala word, spelt the same, and shares a word of its meaning with Carter's first sense (2,163).
2. CDIAL quotes the same word and the meanings agree in other words; each was read by hand (845, `cdial-links.tsv`).
3. Carter himself names the source word, and exactly one CDIAL headword fits (174).

Of several words in one heading, the one that CDIAL quotes has the link and comes first, also where Carter prints it later
(*ruk·paya, ruk·mula* 'tree-foot').

A word is borrowed if either book calls it a loan, also where the other one lists it without a remark. It then points to
CDIAL in `Borrowed_From_Key` and never in `Parameter_ID`; where Turner is unsure ("prob.", "?") it also has the tag
`uncertain`. The importer stops at a word that CDIAL's table marks as a loan and `turner-loans.tsv` lacks. The lending
languages are Pali 302, Portuguese 206, Tamil 199, English 162, Dutch 122, Sanskrit 102, Indo-Aryan 2, Dravidian 1, Malay 1
(14 rows name two languages, 3 none). Carter's mere comparisons are in the audit.

## Corrections to DSAL's text

DSAL types about one headword in 10 differently from the book, mostly joined consonants and the length of *i* and *u*. Every
Sinhala word was compared with the page images by program, and the doubtful ones by eye. `spellings.tsv` says for each
correction what it rests on:

| `evidence` | words | |
|---|---:|---|
| `eye` | 2,791 | read on the enlarged page image |
| 0.80 to 1.00 | 5,293 | the program's own estimate that the correction is right, from the picture, the letter patterns of the book, its alphabetical order, other places with the same word and Monier-Williams' Sanskrit headwords |
| `second reading` | 901 | English; Tesseract reads the same word on the page image |
| `sense` | 426 | English; the book itself has the slip, or the print is damaged |
| `misprint` | 150 | the book has a wrong letter: its own alphabetical order, the meaning and the standard spelling agree against it |

In random samples of the program's own corrections, about 97 of 100 were right inside articles and 99 of 100 in headings.

`repairs.tsv` has one line for each other repair. Its kinds are `head` (heading written out or replaced), `body` (text
mended), `split`, `join` and `insert` (articles run together, cut in two or left out), `label` (DSAL types another word class
than the book prints, 195) and `class` (the book itself prints the wrong word class, 46). A repair that no longer fits its
article stops the importer.
