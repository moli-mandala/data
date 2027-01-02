# Thalho's dictionary of Gadap near Karachi (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for `data/other/forms/20270102-thalho-gadap.csv`. The package
`raw_data/thalho_gadap_2018/` has a README, a per-record audit, a manifest and a seeded sample. The purpose is that of the
earlier Sindh sources: a comparison with Kholosi. Jadgali is one of its possible close relatives, and little of it is printed.

## Source

Mansoor Thalho, *Gaḍāp jā Gul* [flowers of Gadap], Hyderabad: Sambara Publication, 2018 (`thalho2018`). Scan of the whole
book: <https://archive.org/details/san_0156>. The dictionary stands on pp. 38–149, two prefaces and the author's
introduction on pp. 6–37. All is in Sindhi.

The book is in copyright. The package holds words and meanings only. The scan, the running text, the verses and the example
sentences are not kept.

## What became of the 1,009 records

| Result | Records |
|---|---:|
| Read | 992 |
| Left out: sentences | 8 |
| Left out: echo words | 6 |
| Left out: a saying, the name of a clan, a word that the book explains only by itself | 3 |

Names of places and clans, and a Siraiki word without a meaning (p. 147), were not typed at all.

Rows by language: Sindhi 395, Balochi 341, Zadjali (Jadgali) 228, Lasi 28. 47 rows come from the introductions. The rows
carry a native spelling (all but second forms), notes (745), and the tag `uncertain` (112), which marks a doubtful origin
or a doubtful reading. 69 are forms of another word.

## How the rows were checked

- **Against the print, twice.** The book was typed from page images, and every page was read a second time beside the table,
  with doubtful letters enlarged. That corrected some 40 rows, mostly ک and ڪ and the first vowel of a word.
- **Headwords counted.** Both readings went through the typed rows, so a page without a row was never opened. A program then
  counted the headwords on each page image, and all pages without a row were looked at. 15 pages and seven single words had been
  passed over: 104 records, most of them Balochi. They were typed and read twice as well. Nine pages are left without a word:
  stories, verses and names of places (122–125, 130–132) and two letters with which no word begins (140, 147). A test keeps
  watch over this.
- **Letter by letter.** A test compares 34 Sindhi letters with the sounds of the reading. It found one wrong letter that both
  readings had missed, and two Sindhi loans in Balochi whose implosives had been read as plain stops.
- **Words beside words.** All links were compared with those of the same words in the other Sindh sources, in Mewaram's
  dictionary and in the rest of the tables. 83 differ. They were read one by one: the other source has no link, or the word is
  a homonym.
- **Balochi** was compared with Collett's and Mumtaz Ahmad's glossaries (DSAL) and with the Balochi words that Jambu has.
- **Open words beside all of Jambu**, and, once it was in, beside Steingass's Persian dictionary.

## Transcription decisions to review

The profile is `sindhi-books`, as for the five books of `20270101-sindhi-books.md`; it gained the long nasal *ō̃*. The decisions
of that review hold here too. New ones:

- **Balochi** is spelled with Sindhi letters, and the few vowel signs do not tell *ī* from *ē* or *ū* from *ō*. Those vowels
  follow the other sources of Balochi, so they are no evidence by themselves. An implosive letter in a Balochi word (*pāɠ*
  ‘turban’) is kept, since these words come from Sindhi.
- **A final sign for *i*** stands on 19 Balochi headwords (مُشتِ *muśt* ‘fist’) and is not read.
- **‘Wedding’** is printed ژان and زان. Both are kept, as *źān* and *zān*.
- **A word with no speakers named** is taken for the general speech of Gadap, dialect Gadap of Sindhi. Where such a word stands
  in a row of Balochi ones and is Balochi, the note says so.

## Etymology

The book calls 21 words of Sindhi, Jadgali and Lasi Balochi. All other links were assigned here:

| | Words |
|---|---:|
| Inherited: an entry of Turner for Sindhi, Jadgali and Lasi | 327 |
| Inherited: a Proto-Iranian or Proto-Indo-Iranian entry for Balochi | 47 |
| Loans | 288 |
| Forms of another word, which take its origin | 69 |
| Made from another word of the book | 25 |
| Open | 236 |

- **Evidence.** `links.csv` names the word that shows an inherited origin, mostly Turner's Sindhi one. `loans.csv` has the
  loans whose source word is a row of another source. The 16th column of the source file names who stands behind a link, by the
  rules of the earlier review.
- **Lenders.** Persian 132, Arabic 56, Urdu 28, Sindhi 26, English 23, Balochi 22, Portuguese 1. 268 loans hang on their source
  word, 54 of them on a row of Steingass. Jambu has no source word for the other 20, 11 of them English.
- **Loan or inherited.** The rule is the batch's: where Turner lists the same word as inherited, it is inherited here, unless
  its form speaks for a loan. Balochi words with the sounds of Persian are loans.

Choices that somebody else might make differently:

- Jadgali *cʰō*, *sō* and *tō*, which mark the present tense, and *cʰaē* ‘becomes’ stand under 13768 *sthitá*, as Sindhi *tʰō* does.
- *kōnkʰ* ‘when?’, *tōnkʰ* ‘then’ and *yōkʰ* ‘now’ hang on the pronoun in their first part. What the second part is, is open.
- *aī̃* ‘I was’ (pp. 35, 42) stands with the other forms of Sindhi *āhe* ‘is’ under 1031 *ā́kṣēti*.
- *aī* ‘she-goat’ stands under 145 *ajá*. Turner has the Sindhi word there and under 887 *ávi* ‘sheep’.
- Balochi *aur* ‘rain’ is taken for the old word for ‘cloud’, *girōk* ‘lightning’ for a compound of the word for ‘light’.

## Not resolved

- **236 words without an origin:** Sindhi 118, Balochi 66, Jadgali 45, Lasi 7. Many are names of plants, tools and things of the house.
- **Which Balochi this is.** Thalho counts it to the Sulaimani dialect (p. 36), but *h* for *x* in *hudā* ‘God’ speaks for the
  west, and Kalmati says that of the people of Kech and Makran (p. 21).
- **Mixed speech.** The same people speak Jadgali, Balochi and Sindhi, and the book gives many words to two of them. Such a word
  is one row in each language, also where one has it from the other.

## Languages and dialects

No new language. Seven new dialects: Gadap, Jokhia and Khaskheli of Sindhi; the Jadgali of Gadap and that of the Wadhela
Baloch; the Balochi of Gadap and of Kech. Lari and the Sindhi of Kohistan were there. Coordinates are those of Gadap, or of
Turbat for Kech.

## Build and tests

BUILD

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run for the commit. Its checklists would name the whole rebuild, which waits. The
  file is registered there.
