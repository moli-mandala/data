# Thalho 2014: *Akhar Paṭī*, words of Sindh's coast

Mansoor Thalho (منصور ٿلهو), اَکر پَٽي (سامونڊي پٽيءَ جا لفظ) [*Akhar Paṭī: words of the coastal belt*], Hyderabad: Sindhiya Publications, July 2014. Scan: <https://archive.org/details/san2020-143> (PDF page = printed page + 1; PDF page 15 is a misplaced copy of p. 98). The book is in copyright, so only its words and their meanings are here, not the scan.

It is a dictionary of words that Thalho heard from fishermen, herdsmen and old people along the sea, from Mubarak Village west of Karachi to Sir Creek, some 350 km in the districts of Karachi, Thatta and Badin (p. 17). The explanations are in standard Sindhi.

| Variety | Who speaks it | Language in Jambu | Words |
|---|---|---|---:|
| Coast | the people of the coast in general | Sindhi | 2,107 |
| Jats | the Jats, mostly those of the creeks; the book adds “the Jats say” | Jatki | 180 |
| Rehri | the fishing village of Rehri in Karachi | Sindhi | 69 |
| Kalmati | the Kalmati Baloch, who speak Sindhi and no Balochi (p. 11) | Sindhi | 45 |
| Kachchhi | people from Kutch who live at Ibrahim Hyderi (p. 20) | Kachchhi | 28 |
| Ibrahim Hyderi | the fishing town of that name in Karachi | Sindhi | 16 |
| Lari | the rest of Lower Sindh | Sindhi | 1 |

A word that several varieties of one language share is one row with all their dialects, so there are 2,417 rows.

- **The Jats** are a second witness of Jatki beside Baloch and Mirjat (`../baloch_jatki_2003/`), and most words that both books have are the same: *haz* ‘is’, *mēz* ‘buffalo’, *gāz* ‘grass’, *kaṛō* ‘one’, *kʰurāṛī* ‘axe’. Thalho says that the Jats of the creeks and the Mir Jats speak differently (p. 17).
- **Rehri** has *j* for the *z* of other places (p. 17).
- The words of Ibrahim Hyderi, Rehri and the Kachchhi people stand side by side on pp. 20–21.

The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- 551 entries that are names: of clans, villages, creeks, islands and people.
- The example sentences and the verses. Words that stand only there were taken, and their note says so.
- Eight entries that are whole sentences.
- Eleven words whose explanation stays unclear, which `Not_Installed` marks. They are in `words.tsv`.
- **The letters ه and ی.** The book calls itself part 1 and announces a second part (p. 3). None was found.
- Printed pages 14 and 97 are missing from the scan.

## Reading the print

Every page was compared with the scan after it was typed. That corrected about 110 words. In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.

- The vowel signs are printed more often than in the other books. Where one is missing, the reading follows standard Sindhi (Mewaram 1910).
- The sign for *i* before ي is printed for both *ī* and *ē*, and the sign for *u* before و for both *ū* and *ō*. They were read after standard Sindhi, so the difference is not the book's own statement. The column `Native` shows what the print has.
- Words that the book repeats with the same meaning are one row with all their pages.

## Letters and origins

The profile is `sindhi-books`, shared by the five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*. *ŋ* stands for the letter ڱ only; نگ is *ng*.

The book gives no origins. `links.csv` holds those assigned here: the entry of Turner's *Comparative Dictionary* for an inherited word, the lender for a loan. `loans.csv` holds the loans whose source word is a row of some source, mostly of Steingass's Persian dictionary, with the key of that row. 1,056 words have none yet, among them many names of fish, birds and parts of boats.

```sh
make ingest SOURCE=20270101-thalho-coast
```
