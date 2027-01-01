# Junejo and Prem 1994: the language of Thar

Abdul Jabbar Junejo and Hidayat Prem (عبدالجبار جوڻيجو, هدايت پريم), ٿر جي ٻولي [*The Language of Thar*], Hyderabad: Sindhi Language Authority, January 1994, the fifth book of the Authority's series on the dialects of Sindhi. The catalogues of the Authority and of archive.org give 1995; the title page and the preface say 1994. Scan: <https://archive.org/details/san_0346>, whose PDF pages are the printed pages.

Thar is the desert in the south-east of Sindh. The book describes, in Sindhi, how its people speak: Thari, which it counts as a dialect of Sindhi, Dhatki, and the speech of the Parkari Kolis and of the Sodhas. Its centre is a table of two hundred basic words, asked for at Mithi and Umarkot in four languages (pp. 77–86).

| Pages | What | Words | Rows |
|---|---|---:|---:|
| 78–86 | the table of basic words: Sindhi | 209 | 209 |
| | Dhatki | 200 | 200 |
| | Marwari | 209 | 211 |
| | Gujarati | 187 | 187 |
| 127–138 | the list of words at the end: 219 Thari, 36 marked as Dhatki | 255 | 253 |
| 24–27, 47–52, 96, 125–126 | words that the chapters on Thari explain | 94 | 94 |
| 70–76, 97–99 | the same for Dhatki, partly from songs | 195 | 173 |
| 106–111 | the alphabet of Parkari, with examples | 61 | 63 |
| 122–124 | Sodhki, the speech of the Sodhas of Banni in Kachchh, from a study by Parso Gidwani | 20 | 20 |
| 31–35 | Lasi | 25 | 25 |
| 30 | Kachchhi | 6 | 6 |

Where a variety has the same word with the same meaning twice, it is one row that cites both places; that is why there are fewer rows than words. 8 rows are second forms of a word that the book gives beside it.

Some words are older than the book, which names where it has them from:

- The list of Dhatki words on pp. 70–71 is that of Raichand Harijan, *Tārīkh-e Registān* (1975). Brohi prints it, too, in his book on the speech of Sibi (1992, pp. 84–85).
- The Lasi words of pp. 31–33 are from N. A. Baloch's *Belāyan jā Bol*, those of pp. 34–35 from Samo's *Sair-e Kohistān*.
- The words on pp. 26–27 explain verses of Shah Abdul Latif.
- Junejo printed his lists of the dialects (pp. 13–35) again in his book on Lari and Kachchhi (2008, pp. 15–29). Of these lists, all words of Thari (p. 24) are here, but of Lasi and Kachchhi only those that the later book lacks or spells in another way, and none of Upper Sindhi, Vicholi and Lari.

`left-out.tsv` lists 37 cells and words that are not in, with the reason: names of places, answers that belong to another question, print that could not be read.

## Readings

`Printed` has the word as the book spells it, `Reading` the same in Latin letters. All was read by eye from the page images; the machine-made text of the scan was of no use. The book shows a short vowel only here and there. The readings take the other ones from, in this order, the book itself, Mewaram's Sindhi dictionary of 1910, Turner's *Comparative Dictionary*, and for the table also the lists of these languages that Jambu has. Where none of them has the word, `Vowels` says `guessed`, and so does the note of the row (71 rows).

- Dhatki, Marwari and Gujarati have an ḷ, for which the Sindhi letters have no sign (p. 74). The book writes it with l, lh, r or ṛ. It is written ḷ here where the language has it, and the note names the letter of the book. The alphabet of Parkari has a letter of its own for it.
- In the column of Marwari خ is x, the sound that stands for an old s, and a و before a nasal is ɔ, its form of ā: ٽونگ ṭɔŋg 'leg'.
- Sindhi writes every nasal before a stop with ن. The importer gives it the place of that stop (*ŋg, ñj, ṇḍ, mb*) and writes ʰ for the h of ڙھ, لھ, نھ and مھ.
- A misprint is corrected only where the other columns or another list of the language prove the word, and its note quotes the print.
- An answer that does not fit its question keeps its own meaning, with a note: the Gujarati word under 'cut' is the one for 'cat'.

## Varieties

| In the book | Language in Jambu | Dialect |
|---|---|---|
| Sindhi | Sindhi | none |
| Thari | Dhatki | Thari |
| Dhatki | Dhatki | none |
| Sodhki | Dhatki | Sodhki |
| Marwari, Gujarati | Marwari, Gujarati | Thar (Sindh) |
| Parkari | Parkari Koli | none |
| Lasi, Kachchhi | Lasi, Kachchhi | none |

Thari stands under Dhatki because Jambu has the older word lists of Thar there. The book itself counts it as Sindhi, and its words are mostly those of Sindhi.

## Origins

The book has no etymologies, but for a few remarks. `links.csv` holds those that were added for Jambu: each word was looked up in Turner's *Comparative Dictionary* and in Mewaram's dictionary, by form and by meaning. 979 words have an entry of Turner's, and 142 are loans. A `?` marks the 71 that are not certain. The last column of the installed file, `Link_Source`, names the works that support each link and the version of Claude that made it. It is empty for a loan whose source word Jambu does not have, since there is no link; the reason in the tenth column cites the dictionary. Expressions of several words and words without a clear counterpart have no origin.

```sh
make ingest SOURCE=20270101-junejo-prem-thar
```
