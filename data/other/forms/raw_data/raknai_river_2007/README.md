# Raknai 2007: the speech of the boatmen of the Indus

Allahnawaz Raknai (الھنواز رڪڻائي), سنڌي ٻوليءَ جو درياھي لھجو [*The Riverine Dialect of Sindhi*], Hyderabad: Sindhi Language Authority, 2007. ISBN 969-8194-46-0. The whole text, typed, is at <https://library.sindhila.org/book/45>; a scan is no. 61 of the Authority's [other library](https://sindhilanguagelibrary.com/books/info/61).

The book explains, in Sindhi, the words of the people who live on and by the Indus: boatmen, fishermen and the herdsmen of its banks. Many belong to trades that have gone with the boats. According to the preface the words are those of the middle part of Sindh, the districts of Dadu and Nawabshah.

| Chapter | About | Words | Rows |
|---|---|---:|---:|
| 1314 | the water of the river | 69 | 70 |
| 1315 | what people swam on before there were boats | 15 | 15 |
| 1316 | the boats of Sindh | 29 | 30 |
| 1317 | boats of the Panjab, sea ships, animals of the river | 15 | 15 |
| 1318 | the parts of a boat | 125 | 127 |
| 1319 | sailing, towing and loading | 30 | 30 |
| 1320 | other words of the boatmen | 32 | 32 |
| 1321 | nets and fishing | 48 | 51 |
| 1322 | the boats of the lakes | 5 | 5 |
| 1324 | winds | 43 | 43 |
| 1325 | crops and cattle of the river banks | 181 | 188 |
| 1326 | grasses, the water-wheel, hilsa | 70 | 75 |
| 1327 | fish of the river, the lakes and the sea | 156 | 168 |
| **Total** | | **818** | **849** |

The typed text has no page numbers, so Jambu cites the chapter: `chapter 1314` is <https://library.sindhila.org/book/45/read/1314>. The other chapters are the foreword, the preface, an essay on the old settlements of the Indus and a chapter of songs; they explain no words.

- 31 rows are second forms of a word that the book gives beside it.
- The Sindhi explanations stay out of Jambu. `Meaning` is a short English rendering of each.
- The book also lists plants that fish eat and the names of sea fish without a word on what they are. These are in only where Mewaram's dictionary or a field guide explains them, and the note says so. The other 97 names, and nine words of other chapters whose meaning the text does not make clear, are not in; `left-out.tsv` lists them.

## Readings

`Printed` has the word as the typed text spells it, `Reading` the same in Latin letters. The text shows a short vowel only here and there. The readings take the vowels inside a word from, in this order, the book itself, Mewaram's Sindhi dictionary of 1910, and Turner's *Comparative Dictionary*. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (181 rows, most of them with one short vowel).

- Final short vowels are written only where the book has them. Standard Sindhi would have one in every word.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙھ, لھ, نھ and مھ.
- One misprint is corrected, and its note says so: ملين for ملس 'camel's hair'.

## Names of fish

The Latin names come from the book's description together with Mewaram's dictionary, and for fish of the sea with G. Bianchi, *Field guide to the commercial marine and brackish-water species of Pakistan* (Rome: FAO, 1985), <https://www.fao.org/4/r7066e/r7066e00.htm>, which has the Sindhi and Balochi names that fishermen use. Notes such as “Bianchi 1985, p. 49, writes Aal” quote it.

## Origins

The book has no etymologies. `links.csv` holds those that were added for Jambu: each word was looked up in Mewaram's dictionary and in Turner's *Comparative Dictionary*, by form and by meaning. 300 words have an entry of Turner's, and 55 are loans, most of them from Persian and Arabic. A `?` marks the 48 that are not certain. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary. Expressions of several words and words without a clear counterpart have no origin.

```sh
make ingest SOURCE=20270101-raknai-river
```
