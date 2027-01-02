# Brohi 2012: twelve varieties of Sindhi, from *Sindhi in Balochistan*

Dad Muhammad “Khadim” Brohi (ڊاڪٽر داد محمد ”خادم“ بروهي), بلوچستان ۾ سنڌي ٻوليءَ ۽ ادب جو اڀياس [*Study of Sindhi Language and Literature in Balochistan*], Hyderabad: Sindhi Language Authority, 2012 (its book no. 177), ISBN 978-969-9098-37-6. The Authority gives the typed text away at <https://library.sindhila.org/book/57>. This is Brohi's doctoral thesis (University of Sindh); its short form on the speech of Sibi came out in 1992 (`../brohi_sibi_1992/`). The book is in copyright, so only its words and their meanings are here, not the file and not its sentences.

**Pages are those of the PDF from that address, not of the printed book.**

Brohi sets twelve varieties side by side, with one form for each:

| PDF pages | What |
|---|---|
| 11 | a list of 44 words |
| 124–126 | 24 words whose sounds differ |
| 131 | ‘onion’, ‘scissors’, ‘knife’ |
| 132–133 | six words with *h* |
| 137–140 | ‘buttermilk’, ‘squirrel’ and ‘your’, each with a map |
| 141–143 | four sentences |

| Variety | Where | Language in Jambu | Words |
|---|---|---|---:|
| Standard Sindhi | | Sindhi | 77 |
| Utradi, Lari | Upper and Lower Sindh | Sindhi | 80, 85 |
| Machki | the border with Punjab | Sindhi | 82 |
| Kohistani | the hills west of Dadu and Karachi | Sindhi | 83 |
| Jaghdali, Firaki | Sibi and the Kachhi plain | Sindhi | 56, 52 |
| Khetrani | Barkhan | Khetrani | 83 |
| Lasi | Las Bela | Lasi | 79 |
| Jadgali of Makran | Ormara, Pasni, Gwadar, Jiwani | Zadjali | 78 |
| Kachchhi | Kutch | Kachchhi | 76 |
| Thari | Thar | Dhatki | 77 |

A word that several varieties of one language share is one row with all their dialects, so there are 708 rows. Brohi does not say who was asked and where.

`grammar.md` sets the main forms side by side. The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- The forms that the book of 1992 already gives for the same variety, among them most of pp. 132–133.
- The sentences. Their words are here.
- ‘She arrived’ (p. 11), which is two words in some varieties and one in others, and three forms of ‘to him’ (p. 11) in which a letter is missing.
- The dialect words in the remarks on poems, pp. 145–213: some 250 pairs such as *pā̃jo* for *pãhĩjo* ‘own’, nearly all of them spellings or endings that the tables show.

## Reading the print

The text is typed, so the letters are certain, but some stand in the wrong order; the notes name such misprints. The tables give the standard word and no meaning; the meaning here is that of the standard word (Mewaram 1910).

**Short vowels are seldom printed.** In the readings of the standard they follow Mewaram; in those of the dialects they follow the nearest standard word. The column `Native` shows what the print has. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*.

The book gives no origins. `links.csv` holds those assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. `loans.csv` holds the loans whose source word is a row of some source, mostly of Steingass's Persian dictionary, with the key of that row.

```sh
make ingest SOURCE=20270101-brohi-balochistan
```
