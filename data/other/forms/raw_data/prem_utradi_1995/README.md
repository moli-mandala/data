# Prem 1995: the Sindhi of the north

Hidayat Prem (هدايت پريم), اترادي ٻولي [*Utrādī Bolī*, The Language of the North], Hyderabad: Sindhi Language Authority, March 1995. Scan: <https://archive.org/details/san_0345> (PDF page = printed page). The book is in copyright, so only its words and a short English rendering of their meanings are here, not the scan or the Sindhi explanations.

It describes Utradi, the Sindhi of the districts of Khairpur, Sukkur, Shikarpur, Larkana and Jacobabad, and sets it against the standard. The words come from two places:

- **the glossary**, pp. 125–133: 291 words and expressions of the north with their meanings;
- **the chapters** on sounds (pp. 29–41), forms (pp. 42–68), sentences (pp. 69–78) and the influence of Siraiki, Balochi and Brahui (pp. 79–96): the words and forms that the book names as northern, and the words of other languages that it compares.

| Said in | Words | In Jambu |
|---|---:|---|
| the north | 499 | Sindhi, dialect Upper Sind |
| Jacobabad | 2 | the same; the note says so |
| Shikarpur | 13 | Sindhi, dialect Shikarpur |
| Lar, the south | 23 | Sindhi, dialect Lari |
| Kachchhi | 12 | Kachchhi |
| Siraiki | 6 | Siraiki |
| Balochi | 32 | Balochi |
| Brahui | 31 | Brahui |

Two words are both northern and Lari, so the column adds up to 618 for 616 rows.

- **The Kachchhi forms** are those of N. A. Baloch's article on Kachchhi, which the book quotes (pp. 21–22 there).
- **The Balochi words** come from Mehr Abdul Haq's book on Multani and Urdu of 1967 (pp. 283–285 there). Prem takes them for a sign of the Baloch who settled around Jacobabad and Multan. Turner has most of them as Indo-Aryan words, and those are loans *into* Balochi here.
- Many tables of forms repeat those of Memon's book on Shikarpur of 1993 (`memon_shikarpur_1993`), which also has 85 words of this glossary. The two were read side by side.

## What is left out

- The folk texts of chapter 6, and the proverbs and idioms of chapter 8.
- Standard forms, unless the book says that the north has them too, and the plain numerals.
- Three entries of the glossary, listed in `left-out.tsv`: one is misprinted, and two are explained by words that no dictionary at hand has.

## Readings

`Printed` has the word as the book spells it, `Reading` the same in Latin letters. All was typed by eye from the page images and compared with them a second time. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

- The book shows a short vowel now and then. The others come from Mewaram's dictionary of 1910, from Memon's book and from Turner. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (59 rows).
- Final short vowels are written only where the book has them. Standard Sindhi would have one in every word.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙھ, لھ, نھ and مھ (`sindh_batch_2026/typed_book.py`).
- The north says *ṭr, ḍr* and *ḍʰr* where the standard has *ṭ, ḍ* and *ḍʰ* (*puṭr* ‘son’). The book says so on p. 31 but mostly spells the words without the *r*. The readings have it where the book names the word as an example.
- The lists of words that Sindhi shares with Balochi and Brahui (pp. 91–95) have no meanings but for a few words in brackets. The meanings are those of Mewaram's dictionary.

What else sets the north apart by this book: *-m* for standard *-s* in the future, *vīndum* ‘I shall go’ (p. 54); *-ā̃* in the plural of feminine nouns; *-aū̃* for ‘from’; *aū̃* ‘and’; *ā, āh* and *āī* ‘is’.

## Origins

The book has no etymologies, but for remarks on loans. `links.csv` holds those that were added for Jambu: each word was looked up by form and meaning in Mewaram's dictionary, in the other books on the dialects of Sindhi and in Turner's *Comparative Dictionary*, and the loans in Platts, McGregor and Steingass. 290 words have an entry, and 118 are loans. A `?` marks the 35 that are not certain. 202 words are open. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary.

```sh
make ingest SOURCE=20270102-prem-utradi
```
