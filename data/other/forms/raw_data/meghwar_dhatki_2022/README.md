# Meghwar 2022: words of Dhatki beside Sindhi, Kachchhi and Parkari

Phuloo Sundar Meghwar (ڦلو سندر ميگهواڙ), “Comparative Study of Sindhi, Dhatki, and other Native & Neighbouring Languages” (in Sindhi), *Sindhi Boli* 15 no. 2 (2022), pp. 130–162, a journal of the Sindhi Language Authority. Article: <https://journal.sindhila.org/index.php/boli-journal/article/view/42>, under the licence CC BY-NC 4.0. The PDF is typeset; its page is the printed page minus 129.

Meghwar sets Dhatki, the speech of Dhat in Tharparkar, against standard Sindhi, Kachchhi, Parkari and Gujarati, mostly in lists of examples for single sounds and forms (pp. 133–150), and at the end corrects the Dhatki column of an older list (pp. 159–160).

| Language of the article | Rows | In Jambu |
|---|---:|---|
| Dhatki | 219 | Dhatki |
| Thari | 2 | Dhatki, dialect Thari |
| Kachchhi | 28 | Kachchhi |
| Parkari | 10 | Parkari Koli |
| Lari | 3 | Sindhi, dialect Lari |

## The article and the book of 1994

Much of the article repeats Junejo and Prem's book on the language of Thar of 1994, which Jambu has (`junejo_prem_thar_1994`), and the repeated words are not installed a second time:

- the list of two hundred meanings on pp. 150–158 is that of the book, pp. 77–87;
- the column on Thari on p. 133 has the verbs of the book's pp. 47–48, and the ten Thari words on p. 136 are those of its p. 52;
- four of the Kachchhi words stand on its p. 30, and most of the Parkari words of pp. 144–145 on its pp. 109–111.

What is new there are the corrections. Meghwar marks 80 Dhatki words of the list as wrong and gives the right ones on pp. 159–160. 77 of the 80 are in, and the note of each row names the number in the list and the word that it replaces. In four cases (nos. 21, 36, 94, 150) the “right” word is the printed one or stands beside it, and in no. 190 two others are given beside it. The list itself stays in Jambu as it was printed in 1994; the two sources disagree, and the notes here say so.

The table on p. 133 comes after a quotation from Raichand Harijan's *Tārīkh-e Registān* (volume 2, 1988, p. 136), and the remarks on Parkari on pp. 143–145 are quoted from Ghulam Ali Allana's book on Sindhi of 1987 (p. 350).

`left-out.tsv` lists everything that is not in, with the reason.

## Readings

`Printed` has the word as the article spells it, `Reading` the same in Latin letters. All was typed by eye from the pages and compared with the PDF's text.

- Dhatki has an *ḷ* that the Sindhi script has no letter for. The article writes it with ر, ڙ or ل, as it explains on pp. 138 and 145. Where the sound is meant, the reading has *ḷ*, and the note says what is printed.
- ئہ at the end of a word is read *ɛ*, as in the book of 1994. ءَ and zabar are *a*.
- Short vowels that the article does not show come from the book of 1994, from the older lists of Dhatki, Kachchhi and Parkari, and from Turner. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (10 rows).
- Every nasal before a stop is written ن and gets the place of that stop in the import (`sindh_batch_2026/typed_book.py`).
- Two words seem to be misprints and are read otherwise: نجائونڻ ‘to play an instrument’ as *bajāū̃ṇ* (no. 16) and پڙهڻ ‘to fight’ as *biṛʰaṇ* (no. 47). Their notes say so.

## Origins

The article has no etymologies. `links.csv` holds those that were added for Jambu: each word was looked up by form and meaning in the book of 1994, in the other lists of Dhatki, Marwari, Kachchhi and Parkari, and in Turner's *Comparative Dictionary*, and the loans in Platts. 217 words have an entry, and 14 are loans. A `?` marks the 13 that are not certain, and 31 words are open. Words that the book of 1994 has too have the same origin there. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it.

```sh
make ingest SOURCE=20270102-meghwar-dhatki
```
