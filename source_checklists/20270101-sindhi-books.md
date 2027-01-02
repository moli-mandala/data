# Five books in Sindhi on the speech of Sindh and Balochistan (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for the five files below. This is one review for all
five, in the way of `20261231-sindh-batch.md`. Each package has its own README, per-record audit, manifest and seeded
sample. The purpose is the same as that of the batch: a comparison with Kholosi.

## Sources

| Source | Key | Stem `20270101-…` | Package | Records | Rows |
|---|---|---|---|---:|---:|
| Thalho 2014, *Akhar Paṭī*: words of Sindh's coast, among them those of the Jats | `thalho2014` | `thalho-coast` | `thalho_coast_2014` | 2,428 | 2,417 |
| Brohi 1992, *Sibī jī Bolī*: the Sindhi of Sibi, and sixteen varieties beside it | `brohi1992sibi` | `brohi-sibi` | `brohi_sibi_1992` | 1,815 | 1,813 |
| Baloch and Mirjat 2003, *Jatkī Bolī*: the Jatki of Sindh | `baloch2003jatki` | `baloch-jatki-2003` | `baloch_jatki_2003` | 1,406 | 1,399 |
| Brohi 2012, the thesis behind the book of 1992: twelve varieties side by side | `brohi2012balochistan` | `brohi-balochistan` | `brohi_balochistan_2012` | 708 | 708 |
| Junejo 2008, *Lāṛī aĩ Kachchhī*: Kachchhi, Lasi, Lari, Upper Sindhi, Thari | `junejo2008` | `junejo-lari` | `junejo_lari_2008` | 314 | 314 |
| **All** | | | | **6,671** | **6,651** |

Rows by language: Sindhi 4,069, Jatki of Sindh 1,579, Kachchhi 296, Lasi 239, Dhatki 203, Khetrani 144, Zadjali
(Jadgali) 116, Memoni 5.

The five files came in with 6,307 rows on 1 January. On 2 January 344 words of the books on Sibi and on Jatki were added,
and most loans got their source word. The numbers below are those after that; "Build and tests" has both.

The importers share `sindhi_books_2027/sindhi_books.py`, which also explains the columns of `words.tsv`.

### Licences

All five books are in copyright. The Sindhi Language Authority gives four of them away as free PDFs, the thesis also as
text; the scan of Thalho's book is on archive.org. The packages hold words and meanings only. The scans, the files, the
running text and the example sentences are not kept.

## What became of the 6,671 records

| Result | Records |
|---|---:|
| Read | 6,651 |
| Left out, because the explanation in the book is not clear, mostly a Sindhi word that no dictionary at hand has | 18 |
| Left out, the name of a region | 2 |

What was not typed at all is listed in each README. The largest pieces are Junejo's Lari dictionary, some 700 words,
which `WANTED_SOURCES.md` keeps on its list, and 551 names of clans, villages, creeks and islands in Thalho's book.

The rows carry notes (4,254), a native spelling (6,338), a dialect tag (4,522, of which 933 have more than one),
second forms that hang on their word (320), and the tag `uncertain` (1,060).

## How the rows were checked

- **Against the print, twice.** The four scanned books were typed from page images, with doubtful letters enlarged up to
  nine times. Then every page was read again beside the table. The second reading corrected some 345 rows, 110 of them in
  Thalho's book, and added some 1,140 words that the first had left out, 805 of them in the book on Sibi. One reading of
  such a scan is not enough.
- **Pages without a word.** The second reading went along the rows of the table, so it never opened a page that no row
  named. A list of those pages, made on 2 January, showed some 40 pages of the book on Sibi with rules and example sentences
  (pp. 27-34, 65-68 and 99-166). They were typed and read twice: 336 words were new, and 80 known ones got another page. The
  Jatki book gained eight small words from its pages on the local varieties. In the other three the pages without a word
  are prefaces, history, references, verse, or lists that the README names as left out.
- **Letter by letter.** The thesis is typed text. Its tables have 1,165 cells, and the Sindhi letters of each were
  compared by a script with the word that was read there. The notes name the misprints.
- **Seeded samples.** The 20 rows of each package's sample were compared with the page, 100 in all, and agree.
- **A second print.** Junejo's Lasi words also stand in an older book of 1994. Where the two differ, the scan was enlarged
  again, and three readings changed: *ičʰū̃* 'curdled buttermilk', *pizo* 'food given to a newborn' and *akoro* 'of a goat'.
- **Words beside words.** All links of the first four books were compared with the words that Turner lists under the same
  entry, with the nine sources of `20261231-sindh-batch.md` and with Mewaram's Sindhi dictionary of 1910. That moved 124 words to another
  section of their entry and 2 to another entry, and gave 10 open words an origin. A second comparison took in the later
  lists of the batch: 281 words had another link there and were read beside Turner's text. Together with the two checks
  below it changed 67 rows. 28 went to another entry and 4 to another section, 26 became loans, and 3 open words got an
  origin. Thalho's words were set beside these four books and Mewaram while their origins were worked out, and all 1,221
  links were read once more at the end, each beside the word that shows it.
- **Open words beside all of Jambu.** After a complete build every open word was compared with the 2.38 million words of
  the tables: with words of the same spelling and a shared word of meaning, and with words that have the same consonants
  and a shared word of meaning. That gave 43 open words an origin, such as *ōprō* 'stranger', *taɗō* 'mat' and *viɗar*
  'cloud', turned a loan into an inherited word and moved another word to another section.
- **Sounds that show a loan.** An old *l* between vowels is *r* in Sindhi, Kachchhi and Lasi, and an old *s* is *h*. All
  words that keep the *l* or the *s*, or a voiceless stop after a nasal, were read once more.
- **Loans that Turner names.** Words that Turner himself takes as loans in Sindhi, Kachchhi or Lahnda are loans here too.
- **Meanings beside origins.** Some 570 links of the first four books share no word of meaning with their entry. All of
  them were read, and none is wrong.
- **Screens of all rows.** The tests look for open brackets, letters outside the sound profile, languages, dialects and
  tags that are not registered, words that one source has twice, and links to sections that Turner does not have.

## Transcription decisions to review

All five use the profile `sindhi-books`. A specialist may want to look at these choices:

- **Short vowels.** Brohi and Junejo seldom print them. The readings follow the standard Sindhi word, and `Native` shows
  what the print has. So a short vowel in these words is no evidence by itself. Baloch prints the vowel signs; where
  one is missing, the note names the vowel that is not certain. Thalho prints more of them than Brohi and Junejo, but one
  sign for *ī* and *ē* and one for *ū* and *ō*; those follow standard Sindhi.
- **ک and ڪ.** In the type of these books the tall slanted ک is *kʰ* and the wide flat ڪ is *k*.
- **Jatki ڌ between vowels** is read as ð, because Baloch writes it beside ز and زهہ in the same words (*ɠēðū̃*,
  *ɠēzū̃* 'wheat'). ذ is ð as well.
- **Jatki vowels at the end of a word** are kept as printed, although Baloch says that most of them are silent.
- **ڏ** is written ᶑ and not ɗ, because it is retroflex.
- **Meanings** are translated from Sindhi. Those of the thesis are the meanings of the standard word, because its tables
  give none.

## Etymology

The books give no origins. All links were assigned here:

| | Words |
|---|---:|
| Inherited, linked to an entry | 3,659 |
| Loans | 849 |
| Second forms, which take the origin of their main form | 320 |
| Made from another word of the book | 68 |
| Open | 1,755 |

- **Evidence.** `links.csv` in each package names the word that shows the link, mostly Turner's own Sindhi, Kachchhi or
  Lahnda word. The 16th column of the source files names who stands behind a link: Turner's entry and `claude-opus-5-6`
  for an inherited word and for a loan from an entry, the book itself for a form that it gives beside another and where it
  names the lender, and `claude-opus-5-6` alone for the parts of a compound. A loan whose source word Jambu lacks has no
  link, so the column is empty and the lender stands in the tags. Where an entry has sections, the link goes to the section of that word, by the
  rule of `20261231-sindh-batch.md`.
- **Jatki sounds.** *z*, *zʰ* or *ð* stands for an old *s*, *h* or *dh* between vowels (*sazō* 'hare', Sindhi *saho*).
  `grammar.md` in the package lists the changes that the links rest on.
- **Loan or inherited.** The rule is the batch's too: where Turner lists the same word as inherited, it is inherited
  here, unless its form speaks for a loan.
- **Lenders.** Arabic 334, Persian 298, Balochi 69, English 44, Hindi 33, Sanskrit 32, Siraiki 9, Gujarati 8, Urdu 8,
  Brahui 8, Portuguese 4, Pashto 2. Arabic words that came through Persian are labelled Arabic.
- **Source words.** 173 loans hang on an entry, mostly of Turner, and 612 on a word of another source in Jambu: 533 on
  Steingass's Persian dictionary, 27 on Platts's Urdu, 52 on words of Balochi, English, Brahui and others. `loans.csv` in
  each package has the key of that word. It was looked up by the spelling in Arabic letters, because Steingass's rows hold
  only the first meanings. 64 loans have the tags and the reason alone, because no source in Jambu has their source word.
- **Uncertain** links have the tag `uncertain`; 1,060 rows have it, some of them for an uncertain reading.

Choices that somebody else might make differently:

- The short forms of 'to be' (*ā*, *e*, *hae*) stand with Sindhi *āhe* under 1031 *ā́kṣēti*, and 'was', 'were' under 9416
  *bhávati*. *ahā* 'were' in Firaki and Khetrani could belong to either.
- The question and relative words (*keɗe* 'whither?', *jeɗe*, *teɗe*) hang on the stem of 'who?', 'who' and 'that' and are
  marked as uncertain, because Turner has no entry for them. *uhiṛo*, *oṛo* 'like that' stands with *eṛo* 'such' under
  1611 *īdŕ̥śa*, although its first part is the stem of 'that'.
- *jaɗahĩ* 'when' and *taɗahĩ* 'then' stand under 10409 *yadā́* and 5649 *tadā́* as uncertain, since Turner has no Sindhi word
  there. Their *ɗ* goes back to *dd*, as in *saɗu* 'call' (12298 *śábda*), and Punjabi *jad* and *tad* have the same *dd*.
  *kaɗahĩ* 'when?' stays with the stem of 'who?', because Turner has no entry for *kadā́*.
- *ɓāl* 'child', *vāl* 'hair', *ʄālī* 'net' and *kūlo* 'soft' in Jaghdali and Firaki are taken for loans from Siraiki, because
  *nirāṛ* 'forehead', *jīaro* 'alive' and other words there have the *r* of Sindhi.
- *patro* 'thin' is a loan from Hindi, as Turner takes Sindhi *patiro*. By its *r* it could also be old.
- *pāiṇu* 'to put on, pour; to get' has two sources in Turner, 8065 and 8943. It stands under the first.
- Kachchhi *ɠinpaṇ* 'to take, buy' stands under 4236 itself, where Turner has the Kachchhi word, while the same verb of
  the other languages stands under his second section.

## Not resolved

- **1,755 words without an origin.** 1,056 of them stand in Thalho's book, which has many names of fish, birds, grasses and
  parts of boats, 296 in Baloch's and 295 in the book on Sibi. Many are local words that no dictionary at hand has.
- **A misnumbered entry of Turner.** *ɗembū* 'wasp' stands under 5065 like the Panjabi, Khetrani and Sinhala words for
  'hornet' that Jambu has already. The entry is really 5565 *\*ḍēhmu*, which the digital text prints as 5065, so its words
  stand under 'mark of punctuation'. All of them should move together.
- **Jatki** rests on Baloch and Mirjat for the most part. Thalho's 180 words of the Jats of the coast are a second witness:
  48 entries of Turner have a Jatki word in both books, and the forms agree in the main. Words from five other places are
  few (61).
- **Second-hand words.** The Lasi words of Junejo and some Lasi, Lari, Kachchhi and Dhatki words of Brohi come from other
  books, which the READMEs name.

## Languages and dialects

No new language. **21 new dialects:** six places of Jatki (Kachchh, Garhi Khairo, Usta Muhammad, Golo Mir Jat, Sukhyo
Mir Jat, the coast), eight of Sindhi (Jaghdali, Firaki, Machki, Vicholi; the coast, Rehri, Ibrahim Hyderi, the Kalmati
Baloch), four of Dhatki (Thari, Mahrano, Parkar, Samroti), Hasniki of Khetrani, the Kachchhi of Ibrahim Hyderi, and the
Jadgali of Makran under Zadjali, which is another name of Jadgali. Utradi is Mewaram's Upper Sind (`mewaram1910-upper-sind`).
Coordinates are those of a town in the area, which the description names.

**Three names that mislead.** The Jaghdali of Sibi is a dialect of Sindhi, neither the Jadgali of Makran nor the Jatki of
the Mir Jats. Jukes's *Jatki* of 1900 is Saraiki. Baloch's Jatki is none of these.

## Build and tests

**1 January.** Two complete builds were compared row by row: `main` at cf8679f9 with pull request 127, without and with the
five books, as they then were.

- `cldf/forms.csv` grows from 2,379,776 to 2,386,083 rows. The 6,307 new rows are exactly those of the five books. No
  older row is gone, and only the five Kholosi words with a new remark are changed.
- `cldf/edges.csv` gains 3,977 links, all of them on the new rows, and loses none.
- Dialects go from 2,773 to 2,794. No new language.
- One older word lost a wrong meaning link: Burushaski *bas* 'enough; well' no longer stands under WELL, the water well.
  MEN'S HOUSE is a new concept, for Sindhi *otāx*.
- The whole test suite on the tables of the second build: 7,103 passed, 30 skipped, 2 failed. The two fail in the same way
  on the tables without the books, and both concern pull request 127: its file spells Prakrit *dūsāhia* as *dusāhia*, and
  its loan of Kannada *jañjaḍa* takes the place of Kittel's own link.
- `main` at bcbc831d was merged after these builds. That changes no row of the five books, and the 232 tests on sources,
  dialects, bibliography and checklists pass with it.

**2 January.** Two more complete builds, of `main` at 75aef947, without and with the 344 words that were added to the books on Sibi and
on Jatki, the source words of the loans and the dictionary of Gadap (`20270102-thalho-gadap-review.md`):

- The 344 rows arrive, and no older row is gone.
- 606 older rows of the five books change: 533 loans hang on their source word now, 85 rows name more pages, 26 more dialects, and
  seven have another spelling.
- One older link leads elsewhere: Lasi *pā̃je* ‘own’ stands under 5983 *tmán* and no longer under 1135 *ātmán*. Seven name other pages.
- No word of another source gains, loses or changes a link.
- The results of the whole test suite are in the review of the dictionary of Gadap.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run for the commit. Its checklists would name the whole rebuild, which waits. The
  five files are registered there.
