# Brohi 1992: *Sibī jī Bolī*, the Sindhi of Sibi and its neighbours

Dad Muhammad Brohi (ڊاڪٽر داد محمد بروهي), سِبي جي ٻولي [*The language of Sibi*], Hyderabad and Karachi: Sindhi Language Authority, 1992. Scan: <https://sindhilanguagelibrary.com/books/info/203?lang=sd> (PDF page = printed page + 8). It is the short form of a doctoral thesis (`../brohi_balochistan_2012/`), with a preface by N. A. Baloch. The book is in copyright, so only its words and their meanings are here, not the scan.

Three quarters of the words belong to Sibi, which has two dialects of Sindhi. The others are words of sixteen varieties that Brohi sets beside them, many of them in one table (pp. 10–26).

| Variety | Where | Language in Jambu | Words |
|---|---|---|---:|
| Firaki | Sibi and some 30 miles round it | Sindhi | 1,059 |
| Jaghdali | the rest of the Sibi and Kachhi plain | Sindhi | 1,031 |
| Lari, Utradi, Machki, Kohistani | Lower and Upper Sindh, the border with Punjab, the hills west of Dadu and Karachi | Sindhi | 66, 48, 48, 46 |
| Standard Sindhi | the forms of the table of varieties | Sindhi | 31 |
| Lasi | Las Bela | Lasi | 87 |
| Kachchhi | Kutch | Kachchhi | 66 |
| Khetrani, and Hasniki under it | Barkhan; the Silachi near Sibi | Khetrani | 47, 14 |
| Dhatki, Thari, Mahrano, Parkar, Samroti | Thar | Dhatki | 46, 43, 5, 5, 5 |
| Jadgali of Makran | Ormara, Pasni, Gwadar, Jiwani | Zadjali | 38 |
| Memoni | from an article that Brohi quotes on p. 100 | Memoni | 5 |

A word that several varieties of one language share is one row with all their dialects, so the 1,813 rows are fewer than the words of this table.

- **Jaghdali** is neither the Jadgali of Makran nor the Jatki of the Mir Jats (`../baloch_jatki_2003/`), although it is called by both names. It has *h*, not *z*, for an old *s* between vowels.
- **The Jadgali of Makran** is a dialect of `Zadj`, because Zadjali is another name of Jadgali. Brohi calls it “a branch of Sindhi, close to the speech of Las Bela” (p. 6).
- The Lasi, Lari, Kachchhi and Dhatki words of pp. 81–86 are second-hand: Brohi took them from books by Junejo, Allana and Advani, and those of Thar on pp. 84–85 from the late Raichand. On p. 83 the Kachchhi column is headed “Lasi” by mistake.
- Five Memoni words on p. 100 are from a paper by A. M. Memon Sindhi.
- Smaller dialects that Brohi counts under the two of Sibi are named in a note: the Jatki of the Sibi plain, that of Usta Muhammad and Mashkaf and that of Sui, Dera Bugti and Kohlu (pp. 27–29), and the Firaki of the Khajak and Paṇi Pathans (p. 31).
- Brohi does not say who was asked and where. His table has one form for each variety.

`grammar.md` sums up the sounds and the forms. The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- Two names of regions, which `Not_Installed` marks.
- Not typed: suffixes, and forms that only repeat a rule (pp. 39, 42–43, 46–49, 59–60), such as the ablatives of p. 104 and the participles without *i* of pp. 143–148; pronouns with a postposition (pp. 69–70); pairs of rhyming words (pp. 86–98); words that are the same in standard Sindhi (pp. 99, 142); three words of Balochi (p. 34); and the two stories (pp. 167–178), which have no translation.
- The second column of the lower table on p. 86, which has words of Shah Latif's verse and not of Thari.
- Words whose meaning or form was not found: ٽراٽرجڻ (p. 38), ڍروڳو (p. 39), ساٿل (p. 46), کروڙ (p. 64), ٻيلهہ (p. 69), تڏ (pp. 135, 137), هيس and ڏيئي (p. 139), سواءُ (p. 140), لوهو (p. 142), هنڌائو and سنڌائو (p. 143), پرمنڙيو, ڪوليون and تريون (p. 148).

## Reading the print

Brohi explains the words in Sindhi or gives the standard Sindhi word; the meanings here are translated from that. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

**Short vowels are seldom printed.** In the readings they follow standard Sindhi, or the sense of the word where there is none. The column `Native` shows what the print has.

Every page was read twice. The second reading, page by page against the scan, corrected about 100 rows and added 805 that the first had left out. Both had passed over some 40 pages with rules and example sentences (pp. 27–34, 65–68 and 99–166), because no row named them. These were read twice later: 336 words were new, and 80 known ones got another page.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*. *ɬ* is the voiceless l of Brahui, which Brohi hears in the words of some tribes of Thar and Kachchh.

The book gives no origins, only now and then the language that a word comes from; those links name the book first (`import_source.py`). `links.csv` holds the origins assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. `loans.csv` holds the loans whose source word is a row of some source, mostly of Steingass's Persian dictionary, with the key of that row.

```sh
make ingest SOURCE=20270101-brohi-sibi
```
