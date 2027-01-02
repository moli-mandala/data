# Thalho 2018: *Gaḍāp jā Gul*, words of Gadap near Karachi

Mansoor Thalho (منصور ٿلهو), گڏاپ جا گل [*Gaḍāp jā Gul: flowers of Gadap*], Hyderabad: Sambara Publication, 2018. Scan: <https://archive.org/details/san_0156>. A page of the PDF is the printed page + 1 up to p. 24 and + 5 after it, because four pages of photographs have no number. The book is in copyright, so only its words and their meanings are here, not the scan.

Gadap is the hill country north-east of Karachi. The book is a dictionary of the words that Thalho heard there from students and old people (pp. 28–37), with an introduction on Jadgali, Lasi and Kohistani speech by Gul Hasan Kalmati (pp. 6–23). The explanations are in standard Sindhi.

| Variety | Who speaks it | Language in Jambu | Words |
|---|---|---|---:|
| Jadgali | the Jadgals, who live from Karachi to Iran (pp. 12–14) | Jadgali | 193 |
| Wadhela Baloch | a people of Gadap who speak Jadgali (pp. 31, 33, 36) | Jadgali | 70 |
| Lasi | the people of Las Bela | Lasi | 28 |
| Gadap | the people of Gadap in general; also every word for which the book names nobody | Sindhi | 268 |
| Kohistani | the hill country of Sindh, to which Gadap belongs (p. 31) | Sindhi | 84 |
| Lari | Lower Sindh | Sindhi | 65 |
| Jokhia | a people of Gadap and the country round Karachi | Sindhi | 31 |
| Khaskheli | another people of Gadap | Sindhi | 14 |
| Balochi | the Balochi of Gadap; the book adds “the Baloch say” or an example in Balochi | Balochi | 339 |
| Balochi of Kech | Kech in Makran | Balochi | 2 |

A word that several varieties of one language share is one row with all their dialects, and a word of two languages is one row in each, so there are 992 rows.

- **Jadgali** has *cʰ* where Sindhi has *tʰ* (p. 20): *cʰō* for the *tʰō* of the present tense, and *uccʰaṇ* ‘to rise’ for
  *utʰaṇu*, which Lasi and Kohistani share (p. 46). The Wadhela Baloch have *cʰ* too, and *sō* for *tʰō* (p. 33).
  ‘Wedding’ is printed both ژان and زان, and both are kept, as *źān* and *zān*.
- **Balochi.** Thalho counts the Balochi of Gadap to the Sulaimani dialect (p. 36). But words like *hudā* ‘God’ and *haivān* ‘animal’, with *h* for *x* and *ḥ*, have the sounds that Kalmati ascribes to the people of Kech and Makran (p. 21).
- The people of Gadap and Lar say *tū̃* ‘you’ to everyone, and never the polite توهان (p. 34).

The columns of `words.tsv` are explained in `../sindhi_books_2027/sindhi_books.py`.

## What is left out

- Names of places, clans and people.
- The example sentences, the verses, and the running text of the introductions. Words that Kalmati quotes as Jadgali, Lasi or Kohistani were taken from it.
- 17 lines that `Not_Installed` marks: eight sentences, six echo words such as *nanḍ ɓanḍ* ‘sleep and the like’, a saying, the name of a clan, and *tānōk*, which the book explains only by itself. They are in `words.tsv`.

## Reading the print

Every page was compared with the scan twice. Both comparisons went through the typed words, so a page without any typed word was never opened. Then the headwords of every page were counted in its image. That showed 15 pages and seven single words that had been passed over, 104 words in all, most of them Balochi. They were typed and read twice as well.

- In this typeface the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.
- Few vowel signs are printed. Where one is missing, the reading follows standard Sindhi (Mewaram 1910), and for Balochi the other sources of that language. The same goes for ي, which is *ī* or *ē*, and و, which is *ū* or *ō*. So these vowels are not always the book's own statement. The column `Native` shows what the print has.
- Nineteen Balochi headwords have a sign for *i* at the end (مُشتِ *muśt* ‘fist’). It is kept in `Native` and not read.

## Letters and origins

The profile is `sindhi-books`, shared by the earlier five books. It writes ᶑ for *ɗ*, because ڏ is retroflex, and c, cʰ, ś, ź for *č, čʰ, š, ž*.

The book gives no origins, except that it calls 21 words of Sindhi, Jadgali and Lasi Balochi. The others were assigned here and are in two tables:

- `links.csv` names entries of Jambu: Turner's *Comparative Dictionary* for an inherited word of Sindhi, Jadgali or Lasi, a Proto-Iranian or Proto-Indo-Iranian entry for one of Balochi, and the lender of a loan.
- `loans.csv` has the loans whose source word is a row of some source, such as the Balochi words of this book and the Persian and Arabic ones of Steingass and of other dictionaries.

236 words have no origin yet, 66 of them Balochi. Jambu has no source word for 20 of the 288 loans.

```sh
make ingest SOURCE=20270102-thalho-gadap
```
