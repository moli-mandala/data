# Baloch and Mirjat 2003: *Jatkī Bolī*, the Jatki of Sindh

Nabi Bakhsh Khan Baloch (ڊاڪٽر نبي بخش خان بلوچ) with Muneer Ahmed Mirjat (منير احمد ميرجت), جتڪي ٻولي [*The Jatki language*], Hyderabad: Sindhi Language Authority, 2003, 154 pages, ISBN 969-8194-52-5. Scan: <https://sindhilanguagelibrary.com/books/info/38?lang=sd>. The book is in copyright, so only its words and their meanings are here, not the scan and not its sentences.

Jatki is the speech of the Jat tribes who call themselves Baloch: in Sindh the Mir Jats, in Kachchh the Lutiyar Jats. Mirjat is a native speaker, and his village, Bahar Khan Mirjat, is the base of the book. Words from five other places carry a dialect: Golo Mir Jat and Sukhyo Mir Jat (taluka Hala), Garhi Khairo, Usta Muhammad and Kachchh. This is neither Jukes's *Jatki*, which is Saraiki, nor the Jaghdali of Sibi (`../brohi_sibi_1992/`), a dialect of Sindhi that is also called Jatki. The chapter on Jatki in Baloch's history of Sindhi is another source, `../baloch_jatki_1990/`; the book has most of its words again.

| | Words and forms | Installed |
|---|---:|---:|
| From the dictionary, pp. 119–144 | 891 | 885 |
| Only in the grammar, the example sentences and the conversations, pp. 34–116 | 515 | 514 |
| **All** | **1,406** | **1,399** |

- 259 rows are forms of another word, such as a past tense, an oblique or a plural, and hang on it (`Lemma`).
- Seven words are left out, because the Sindhi word that explains them could not be found in any dictionary at hand. `Not_Installed` marks them.
- Not typed: the examples of pp. 69–73 that repeat one pattern for each person (“with me, with you, with him”), and the chapters on the history of the Jats and on Shah Latif, pp. 9–33. 300 sentences were typed and translated, to find words that the dictionary lacks; they are not here.

`grammar.md` sums up the sounds, the forms and the differences between the places. The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## Reading the print

The book explains each word in Sindhi, and the meanings here are translated from that. `Printed` is the word in Sindhi letters, `Reading` the same in Latin letters. ڪ is *k* and ک is *kʰ*, as in Sindhi. ي is *ī* and ے is *ē*. ڌ between vowels is read *δ*, because Baloch writes it beside ز and زهہ in the same words (*ɠēδū̃*, *ɠēzū̃* ‘wheat’). A vowel sign at the end of a word is kept in the reading, although Baloch says that most such vowels are silent (p. 42). Where the print lacks a vowel sign that the word needs, the note names the vowel that is not certain. The 308 words without `Printed` come from the pages on grammar and were read from the page without typing the Sindhi letters.

The scan is small and its groups of dots run together, so doubtful letters were enlarged nine times. Every page was read twice. The second reading corrected about 115 rows, mostly in vowel signs and in letters that differ by their dots, and added 186 words. A later look at the pages on the local varieties (pp. 103–116) added eight small words, such as *tū̃* and *atun* beside *atō* ‘you’.

Known problems:

- Some verbs are spelled differently in the dictionary and the grammar (*ɓazʰaṇ* and *ɓaδaṇ* ‘to tie’). Both are kept.
- *māz* is ‘meat’ here (pp. 34, 41). The book of 1990 has the word for ‘man’ beside it. The Jats of Sindh's coast say
  *māz* for ‘man’ (Thalho 2014, p. 157), so there may be two words.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, ð for *δ*, and c, cʰ, ś, ź for *č, čʰ, š, ž*.

The book gives no origins. `links.csv` holds those assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. `loans.csv` holds the loans whose source word is a row of some source, mostly of Steingass's Persian dictionary, with the key of that row. The origins rest on the sound changes that `grammar.md` lists, such as *z*, *zʰ* or *δ* for an old *s*, *h* or *dh* between vowels: *sazō* ‘hare’, Sindhi *saho*.

```sh
make ingest SOURCE=20270101-baloch-jatki-2003
```
