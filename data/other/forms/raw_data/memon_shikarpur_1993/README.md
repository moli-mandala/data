# Memon 1993: the Sindhi of Shikarpur

Memon Abdul Majid Sindhi (ميمڻ عبدالمجيد سنڌي), شڪارپور جي ٻولي [*Śikārpur jī Bolī*, The Language of Shikarpur], Hyderabad: Sindhi Language Authority, 1993. Scan: <https://archive.org/details/san_0347> (PDF page = printed page + 1). The book is in copyright, so only its words and a short English rendering of their meanings are here, not the scan or the Sindhi explanations.

Shikarpur lies in the north of Sindh. The book sets the speech of the town against standard Sindhi and, in places, against that of other parts. The words come from two places:

- **the glossary**, pp. 87–102: 136 words and expressions with their meanings;
- **the chapters** on dialects (p. 22), on sounds and forms (pp. 34–78) and on peculiarities and loanwords (pp. 79–86): the words and forms that the book names as those of Shikarpur, and those of other parts that it compares.

| Said in | Words | In Jambu |
|---|---:|---|
| Shikarpur | 354 | Sindhi, dialect Shikarpur |
| the north (“Sireli”) | 3 | Sindhi, dialect Upper Sind |
| Larkana | 12 | the same; the note says so |
| Jacobabad | 5 | the same; the note says so |
| Lar, the south | 24 | Sindhi, dialect Lari |
| Kohistan | 4 | Sindhi, dialect Kohistan |
| Machki, Firaki, Jaghdali | 4 each | Sindhi, the dialects of Brohi's books |
| Thari | 8 | Dhatki, dialect Thari |
| Kachchhi | 5 | Kachchhi |

One row can have several places, so the column adds up to more than the 409 rows.

## What is left out

- The idioms (pp. 103–108), the sample sentences (pp. 109–110) and the verses.
- Standard forms, unless the book sets them beside those of Shikarpur as the same.
- Examples that are the same words as in the standard, or that the book does not explain. `left-out.tsv` lists them by page.

## Readings

`Printed` has the word as the book spells it, `Reading` the same in Latin letters. All was typed by eye from the page images and compared with them a second time. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

- The book shows more short vowels than most. The others come from Mewaram's dictionary of 1910, from Prem's book of 1995 and from Turner. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (14 rows).
- Final short vowels are written only where the book has them. Standard Sindhi would have one in every word.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙھ, لھ, نھ and مھ (`sindh_batch_2026/typed_book.py`).
- Words with Arabic letters are read as they are spoken in Shikarpur: ص as *s*, ع as nothing, but خ, غ, ف and ق as *x, ɣ, f* and *q*, which the town keeps, as the book says on p. 39.
- `Note` gives the standard form that the book sets beside a word, and the word of Mewaram's dictionary where its meaning differs.

What sets Shikarpur apart by this book: *ṭr, ḍr, ḍʰr, ṭʰr* for standard *ṭ, ḍ, ḍʰ, ṭʰ* (pp. 39–40); participles without *n*, *haldo* ‘going’ for *halando*, also in the districts of Shikarpur, Sukkur and Jacobabad, but not in Larkana and Khairpur (pp. 65–67); *-m* for *-s* in *vīndum* ‘I shall go’ and *viyum* ‘I went’ (pp. 52–56); *-aū̃* for ‘from’ (p. 57); *-ā̃* in the plural of feminine nouns (pp. 74–75); *mā̃* for ‘I’, which the book also has from Firaki, Jaghdali, Lasi, Jadgali, Kohistani and Khetrani (p. 42). In Larkana people say *g* for *ɣ*, *kʰ* for *x*, and mix *f* with *pʰ* and *ś* with *cʰ* (pp. 39–40).

## Origins

The book has few etymologies, mostly of loans. `links.csv` holds those that were added for Jambu: each word was looked up by form and meaning in Mewaram's dictionary, in the other books on the dialects of Sindhi and in Turner's *Comparative Dictionary*, and the loans in Platts, McGregor and Steingass. 263 words have an entry, and 69 are loans. A `?` marks the 25 that are not certain. 74 words are open. Words that Prem's book has too have the same origin there. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary.

```sh
make ingest SOURCE=20270102-memon-shikarpur
```
