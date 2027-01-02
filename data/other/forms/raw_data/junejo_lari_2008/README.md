# Junejo 2008: words of Lari, Upper Sindhi, Lasi, Thari and Kachchhi

Abdul Jabbar Junejo (ڊاڪٽر عبدالجبار جوڻيجو), لاڙي ۽ ڪڇي (سنڌيءَ جا ٻہ محاورا) [*Lari and Kachchhi, two dialects of Sindhi*], Hyderabad: Sindhi Language Authority, 2008, ISBN 978-969-9098-10-9. Scan: <https://sindhilanguagelibrary.com/books/info/78?lang=sd> (PDF page = printed page + 1). The book is in copyright, so only its words and their meanings are here, not the scan.

| Variety | Where | Language in Jambu | Pages | Words |
|---|---|---|---|---:|
| Kachchhi | Kutch | Kachchhi | 17–18, 74–78 | 126 |
| Lasi | Las Bela | Lasi | 20–22 | 73 |
| Lari | Lower Sindh | Sindhi | 15–20, 27–29, 64, 78 | 58 |
| Utradi, which the book also calls Siro | Upper Sindh | Sindhi | 15–16, 28–29 | 36 |
| Thari | Thar | Dhatki | 19 | 25 |
| Vicholi | the middle of Sindh | Sindhi | 16–17 | 6 |

A word that two varieties of one language share is one row with both dialects, so there are 314 rows.

- The Lasi words are second-hand: Junejo took them from N. A. Baloch, ٻيلاين جا ٻول [*Songs of the people of Bela*], a collection of Lasi verse with notes.
- The list of pp. 77–78 is from Baloch's article on the borders of Sindhi and the dialect of Kutch in *Mehran jun maujun* (Karachi 1956), pp. 236–240.

The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- **The Lari dictionary, pp. 30–61**, some 700 words with explanations in Sindhi. It is still to come (see `WANTED_SOURCES.md`).
- The Firaki words of pp. 23–25, which Junejo copied from Brohi's book on Sibi (`../brohi_sibi_1992/`).
- The Kachchhi prose of pp. 73–74, verses, idioms, proverbs and names.

## Reading the print

Junejo explains the words in Sindhi; the meanings here are translated from that. Short vowels are seldom printed. In the readings they follow the nearest Sindhi word, or are a guess where there is none; the column `Native` shows what the print has. Every page was read twice. The second reading, page by page against the scan, corrected 22 rows and added 149.

What the book says about the sounds: Lasi has ɓ for v (*ɓeṭʰo* ‘sat’), j for y and for the z of Arabic words (*jād* ‘memory’, *jāt* ‘caste’) and čʰ for tʰ in *učʰaṇ* ‘to rise’. The north keeps ṭr, ḍr and ḍʰr where the standard has ṭ, ḍ and ḍʰ. The plural of nouns in -a ends in -ā̃ in the north, -ū̃ in Lar and -ẽ in Kutch.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*.

The book gives no origins. `links.csv` holds those assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. `loans.csv` holds the loans whose source word is a row of some source, mostly of Steingass's Persian dictionary, with the key of that row.

```sh
make ingest SOURCE=20270101-junejo-lari
```
