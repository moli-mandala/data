# Brohi 1992: *Sibī jī Bolī*, the Sindhi of Sibi and its neighbours

Dad Muhammad Brohi (ڊاڪٽر داد محمد بروهي), سِبي جي ٻولي [*The language of Sibi*], Hyderabad and Karachi: Sindhi Language Authority, 1992. Scan: <https://sindhilanguagelibrary.com/books/info/203?lang=sd> (PDF page = printed page + 8). It is the short form of a doctoral thesis (`../brohi_balochistan_2012/`), with a preface by N. A. Baloch. The book is in copyright, so only its words and their meanings are here, not the scan.

Two thirds of the words belong to Sibi, which has two dialects of Sindhi. The others are words of fifteen varieties that Brohi sets beside them, many of them in one table (pp. 10–26).

| Variety | Where | Language in Jambu | Words |
|---|---|---|---:|
| Firaki | Sibi and some 30 miles round it | Sindhi | 801 |
| Jaghdali | the rest of the Sibi and Kachhi plain | Sindhi | 788 |
| Lari, Utradi, Machki, Kohistani | Lower and Upper Sindh, the border with Punjab, the hills west of Dadu and Karachi | Sindhi | 66, 48, 48, 46 |
| Standard Sindhi | the forms of the table of varieties | Sindhi | 31 |
| Lasi | Las Bela | Lasi | 87 |
| Kachchhi | Kutch | Kachchhi | 66 |
| Khetrani, and Hasniki under it | Barkhan; the Silachi near Sibi | Khetrani | 47, 14 |
| Dhatki, Thari, Mahrano, Parkar, Samroti | Thar | Dhatki | 46, 43, 5, 5, 5 |
| Jadgali of Makran | Ormara, Pasni, Gwadar, Jiwani | Zadjali | 38 |

A word that several varieties of one language share is one row with all their dialects, so the 1,477 rows are fewer than the words of this table.

- **Jaghdali** is neither the Jadgali of Makran nor the Jatki of the Mir Jats (`../baloch_jatki_2003/`), although it is called by both names. It has *h*, not *z*, for an old *s* between vowels.
- **The Jadgali of Makran** is a dialect of `Zadj`, because Zadjali is another name of Jadgali. Brohi calls it “a branch of Sindhi, close to the speech of Las Bela” (p. 6).
- The Lasi, Lari, Kachchhi and Dhatki words of pp. 81–86 are second-hand: Brohi took them from books by Junejo, Allana and Advani, and those of Thar on pp. 84–85 from the late Raichand. On p. 83 the Kachchhi column is headed “Lasi” by mistake.
- Brohi does not say who was asked and where. His table has one form for each variety.

`grammar.md` sums up the sounds and the forms. The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- Two names of regions, which `Not_Installed` marks.
- Not typed: forms that only repeat a rule (pp. 39, 42–43, 46–49, 59–60), pronouns with a postposition (pp. 69–70), pairs of rhyming words (pp. 86–98), suffixes (pp. 98–116), the syntax (pp. 128–166), and the two stories (pp. 167–178), which have no translation.
- The second column of the lower table on p. 86, which has words of Shah Latif's verse and not of Thari.
- Five words whose meaning was not found: ٽراٽرجڻ (p. 38), ڍروڳو (p. 39), ساٿل (p. 46), کروڙ (p. 64), ٻيلهہ (p. 69).

## Reading the print

Brohi explains the words in Sindhi or gives the standard Sindhi word; the meanings here are translated from that. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

**Short vowels are seldom printed.** In the readings they follow standard Sindhi, or the sense of the word where there is none. The column `Native` shows what the print has.

Every page was read twice. The second reading, page by page against the scan, corrected about 100 rows and added 805 that the first had left out.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*. *ɬ* is the voiceless l of Brahui, which Brohi hears in the words of some tribes of Thar and Kachchh.

The book gives no origins. `links.csv` holds those assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan.

```sh
make ingest SOURCE=20270101-brohi-sibi
```
