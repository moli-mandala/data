# The Odisha government's courses in its tribal languages (2018)

Twenty-one small books that teach field staff and teachers in the tribal districts of Odisha the language of the people they
work with. They were printed in November 2018 by the Special Development Councils of the districts (Planning and Convergence
Department, Government of Odisha, Bhubaneswar), like the twenty dictionaries in [`odia_tribal_2018`](../odia_tribal_2018/README.md),
and each is called *Sarala (Tribhasi) Bhasha Sikshyana Pustika*, 'simple (trilingual) language course'.

All of them translate **the same 364 words and 370 sentences**, side by side in English, Odia and the language. So one line of
the list can be compared across all 19 languages, and Santali and Bhatri, which have no dictionary in the series that can be
read by machine, are in.

| archive.org | citation key | book | in Jambu | cells | rows | with an origin |
|---|---|---|---|---:|---:|---:|
| [74099](https://archive.org/details/in.gov.tribals.74099) | `amanatya2018bhatricourse` | Bhatri-Desia | Bhatri | 362 | 463 | 288 |
| [74100](https://archive.org/details/in.gov.tribals.74100) | `gamango2018saoracourse` | Saora | Sora | 364 | 642 | 196 |
| [74101](https://archive.org/details/in.gov.tribals.74101) | `murmu2018santalicourse` | Santali | Santali | 367 | 419 | 234 |
| [74102](https://archive.org/details/in.gov.tribals.74102) | `oram2018sadricourse` | Sadri | Sadri | 364 | 381 | 287 |
| [74103](https://archive.org/details/in.gov.tribals.74103) | `oram2018oraoncourse` | Oraon | Kurukh | 364 | 412 | 284 |
| [74104](https://archive.org/details/in.gov.tribals.74104) | `munda2018mundacourse` | Munda | Mundari | 363 | 438 | 224 |
| [74105](https://archive.org/details/in.gov.tribals.74105) | `wadaka2018kuvicourse` | Kuvi | Kuvi | 361 | 479 | 308 |
| [74106](https://archive.org/details/in.gov.tribals.74106) | `digal2018kuicourse` | Kui | Kui | 362 | 466 | 273 |
| [74107](https://archive.org/details/in.gov.tribals.74107) | `madakami2018koyacourse` | Koya | Koya | 364 | 429 | 244 |
| [74109](https://archive.org/details/in.gov.tribals.74109) | `tappo2018kisancourse` | Kisan | Kurukh | 364 | 382 | 255 |
| [74110](https://archive.org/details/in.gov.tribals.74110) | `naik2018khadiacourse` | Khadia | Kharia | 364 | 404 | 220 |
| [74111](https://archive.org/details/in.gov.tribals.74111) | `juanga2018juangcourse` | Juang | Juang | 364 | 425 | 214 |
| [74112](https://archive.org/details/in.gov.tribals.74112) | `bandia2018hocourse` | Ho | Ho | 367 | 404 | 204 |
| [74113](https://archive.org/details/in.gov.tribals.74113) | `gond2018gondicourse` | Gondi | Gondi | 364 | 431 | 273 |
| [74114](https://archive.org/details/in.gov.tribals.74114) | `muduli2018gadabacourse` | Gadaba | Gutob | 363 | 391 | 191 |
| [74115](https://archive.org/details/in.gov.tribals.74115) | `muduli2018didayicourse` | Didayi | Gtaʔ | 364 | 431 | 143 |
| [74116](https://archive.org/details/in.gov.tribals.74116) | `kirsani2018bondacourse` | Bonda | Remo | 364 | 377 | 145 |
| [74117](https://archive.org/details/in.gov.tribals.74117) | `jagat2018bhunjiacourse` | Bhunjia | Bhunjia | 364 | 379 | 263 |
| [74118](https://archive.org/details/in.gov.tribals.74118) | `sardar2018bhumijcourse` | Bhumija | Mundari | 366 | 393 | 223 |
| [74120](https://archive.org/details/in.gov.tribals.74120) | `bariha2018binjhalcourse` | Binjhal | Binjhwari | 364 | 378 | 255 |
| [74121](https://archive.org/details/in.gov.tribals.74121) | `naik2018bhuyancourse` | Bhuiyan | Odia | 364 | 405 | 273 |
| | | | **19 languages** | **7,643** | **8,929** | **4,997** |

"Gadaba" is Gutob here, not the Dravidian language of that name, and "Didayi" is Gtaʔ. Kisan and Oraon are Kurukh, Bhumija and Munda
are Mundari, and Bhuiyan is an Odia dialect. Compilers, councils and dates are in `cldf/sources.bib`.

## Source and scope

- **Text:** the PDFs of the Ministry of Tribal Affairs' repository, as they stand at archive.org under the numbers of the
  table, downloaded on 1 January 2027. `import_source.py` has their SHA-256. The PDFs are not in this repository.
- **Licence:** CC BY 4.0. The items at archive.org name no licence. Global Voices reported on 19 October 2019 that the state
  has published "language texts (bi-lingual dictionaries and trilingual proficiency modules)" under this licence
  (<https://globalvoices.org/2019/10/19/the-indian-state-of-odisha-publishes-online-dictionaries-in-21-indigenous-languages/>).
- **Included:** the pronouns (pp. 1–3) and the word lists (pp. 15–28): parts of the body, nature, kinds of land, crops, flowers,
  trees, the house, tools, days, months and seasons, and 78 verbs. Seven words more stand in single books: three seasons in
  the Santali one, 'to you' in the Kuvi one and the pronouns for two persons in the case tables of the Ho and Bhumija ones.
- **Left out:** the other forms in the tables of cases (pp. 4–14) and tenses (pp. 29–37), which repeat a few words, and the sentences
  (from p. 38 on), which are kept in `sentences.csv.gz`.

The list gives 7,643 cells. 7,565 give at least one row, 77 repeat a word of the same book with the same meaning, and one gives
none: beside 'flax plant' the Didayi book names another plant, the siali creeper. Ten cells are empty or missing in the books.

## Files

| file | what it is |
|---|---|
| `items.csv` | the common list: number, English and Odia as printed, the English meaning in Jambu, a remark |
| `words/<citation key>.csv` | every cell of a book: printed page, number of the item, the cell as printed, its single words, the reason if it is left out, a remark |
| `import_source.py` | makes the rows from the two; has the archive numbers, the checksums and the rules for Ol Chiki |
| `sentences.csv.gz` | the 370 sentences of each book with their number, in English, Odia and the language; not in the tables |
| `odia-tribal-courses-audit.jsonl` | every cell with its rows or the reason why it has none |
| `odia-tribal-courses-manifest.json`, `odia-tribal-courses-sample.json` | counts and checksums; the sample that the seed draws |
| `sample-review.csv` | what the comparison of that sample with the page images found |

```sh
make ingest SOURCE=20270101-odia-tribal-courses
```

This needs neither the network nor the PDFs. The files were made once from the PDFs and are now edited by hand. An
`Entry_Key` is the citation key, the printed page and the number of the item (`digal2018kuicourse:p16:93`), with `:v2` for the
second word of a cell. It must not change any more. The number is the same in all books.

## From cells to rows

- **The PDFs have a text layer** in an old font (Akruti), whose codes stand for pieces of Odia letters; the converter of the
  dictionaries puts them together in Unicode. The Santali words are in a font for Ol Chiki, and each of its codes was compared
  with the drawing of the letter.
- **The rows of the tables were matched with the common list** by their English and Odia words.
- **Several words** in a cell, divided by a stroke or a comma, are rows of their own, 1,308 cells. The books do not say how they belong
  together, so they are not linked with each other.
- **Some 50 letters** whose signs the typists had put in an impossible order, such as a vowel sign before its consonant, were put right.
  Nothing else was changed in the words. Where a cell names something else than its line, the meaning is that of the word: the Oraon book
  gives its words for 'buttocks' and 'anus' beside 'trunk'.
- **The English meaning** follows the English and the Odia of the book. In eight lines the printed English is wrong or hard to understand
  ("Moonbean" for crape jasmine, "Plane" for a harrow, "Thou" for 'you' of several people). There the meaning follows the Odia, and the
  note says what the book has.
- **Notes** begin with the Odia word.

## Spelling and sounds

`Native` is the printed spelling, and `Form` is this spelling letter by letter in Latin script, as in the dictionaries. Their
[README](../odia_tribal_2018/README.md#spelling-and-sounds) explains what the Odia letters stand for in each language and what they
leave out. The Bhatri book is written by the profile of the Indo-Aryan volumes.

The Santali book is the only one in a script of its own, **Ol Chiki**, which writes the sounds fully (`conversion/olchiki-santali.txt`):

- ᱜ ᱡ ᱫ ᱵ at the end of a syllable are the checked consonants, here `k’ c’ t’ p’`; before a vowel, or with the sign ᱽ, they are *g j d b*.
- ᱚ is the open *ɔ*, for which Campbell's dictionary of 1899 writes *o*; ᱟᱹ is *ạ* (Jambu's *ə*).
- ᱬ, here `ṇ`, answers to Campbell's *ṛ* after a nasal vowel: *araṇ* 'yoke' is his *arãṛ*, *kaṇba* 'plough handle' his *kãṛba*.
- ᱶ, here `ṽ`, is a nasal *w*: *nɔṽa* 'this'.

Some habits of single books: Kisan writes *h* where other Kurukh sources have *x* (*hāpnā* is *xappnā* 'to swallow' or *xāpnā* 'to guard'), and
Bhatri leaves out *h-* and aspiration (*āt* 'hand', *pul* 'flower').

## Places

The prefaces name the same areas as those of the dictionaries, so the courses share their dialects. Two are new in `cldf/dialects.csv`:
`odisha2018-bhatri`, at Papadahandi in Nabarangpur district, and `odisha2018-santali`, at Rairangpur in Mayurbhanj district.

## Links

The books say nothing about origins. The 4,997 links are Jambu's own and stand in
`data/other/forms/etymologies/20270101-odia-tribal-courses.csv`; each note names the words that were compared, and the source of a link
names the work that supports it (an entry of Turner or DEDR, a Munda set, the dictionary that has the source word) and then the version
of Claude that made it, `claude-opus-5-6`. Those of the ten books of Munda languages were added on 2 January 2027.

| | five Indo-Aryan courses | six Dravidian courses | ten Munda courses |
|---|---:|---:|---:|
| words | 2,006 | 2,599 | 4,324 |
| inherited, an entry of Turner (CDIAL) | 1,208 | | |
| inherited, an entry of DEDR, or its and DBIA's sets for 'axe' and 'sun' | | 1,065 | |
| inherited, a Munda set | | | 1,060 |
| borrowed, an entry of Turner | 121 | 545 | 773 |
| borrowed, an entry of DEDR | 15 | 1 | |
| borrowed, a source word that Turner lacks | 22 | 26 | 161 |
| **with an origin** | **1,366** | **1,637** | **1,994** |
| of these uncertain | 8 | 7 | 61 |

They were found and judged as in the dictionaries: a link needs both sound and meaning, an inflected word leads to the entry of its
base, phrases and compounds are not linked, and in the Dravidian and Munda books every Indo-Aryan word is a loan. The list was
read line by line across the eleven Indo-Aryan and Dravidian books, so that the same word leads to the same entry everywhere. The Munda
words were compared together with those of the dictionaries. 76 links are uncertain (`Status`), and the note says so.

## Reviews

Claude Opus 5.6 read the PDFs, worded the meanings, chose the links and did these reviews. No speaker of Odia or of the languages
has checked them.

| what was compared | what it changed |
|---|---|
| each line of the list across the 21 books | cells that hold another word, letters in the wrong order |
| the 419 Santali words with the other Santali sources in Jambu | no letter was wrong: 204 have the same spelling there, 101 differ in little, mostly in *ɔ* for *o*, and the others are phrases, names of days and plants, or words the others lack |
| 790 words with an origin with the same words of the dictionary in the same language | 778 agreed; the other 12 were settled, some of them by correcting the dictionary's link |
| 948 words with those of other languages in the dictionaries | differences are kept where the language calls for them |
| all links to DEDR, a second time, with the word that was compared | 1 link, and the word named in some 90 notes |
| links to Turner with the numbered sections of their entry | 22 candidates, of which those that fit were moved |
| the Munda words with every Munda word that had an origin, with those of the dictionaries, with Turner and with the dictionaries of the lending languages | the steps and what each changed are in the [README of the dictionaries](../odia_tribal_2018/README.md#reviews) |
| a seeded sample of 20 rows with the page images (`sample-review.csv`) | no error |
