# Praharaj's Odia dictionary (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/praharaj_odia_1931/README.md); this is the review.

| | |
|---|---|
| Source | Gopal Chandra Praharaj, *Purnnachandra Ordia Bhashakosha*, seven volumes, Cuttack 1931–1940; the digital edition of the Digital South Asia Library (DSAL), 9,272 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `praharaj1931` |
| Installed | `data/other/forms/20261231-praharaj-odia.csv` (164,393 rows) and `.yaml`, `append_order` 173; its etymology sidecar (2,163 links of the importer, and the later ones below) |
| Package | `data/other/forms/raw_data/praharaj_odia_1931/` |
| Profile | `conversion/cdial.txt`, as for CDIAL's own Odia words |
| Tests | `tests/test_praharaj_odia_1931.py` |

## From entries to rows

The 148,261 entries hold 155,389 words, because one entry can hold several. Each of them has a row, and so has each of the
9,004 further spellings and forms that an entry lists. The audit has every entry with its words, its rows and its repairs.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,907 |
| borrowed from a CDIAL headword | 7,621 |
| borrowed from another word inside a CDIAL entry (sidecar) | 2,163 |
| other spellings and forms of another row | 32,149 |
| derived from another word of the book | 1,017 |
| marked as loanwords, without a link of the importer | 63,128 |
| without a link of the importer or a loan mark | 52,408 |

## Decisions to review

- **Turner's placing decides.** His Odia words largely come from this book. Where CDIAL has the same word with the same
  meaning (3,506 rows), his entry and his "→" for loans stand.
- **Praharaj's source words are often guesses.** He names one for native words too, and not in Turner's spelling. 11,369
  rows are linked because the word that he names is a headword of CDIAL's, or a word inside an entry, and sound and meaning
  fit. 424 fit another entry clearly better, and 1,409 were decided by reading. These 1,833 name Claude Opus 5.6 as their
  source (`Link_Source`, or `Source` in the sidecar). A source word that Turner lacks or that does not fit only stands in
  `Etymology`.
- **Loan or inherited.** What the book marks as Sanskrit is borrowed from the Sanskrit word itself, but for 86 words that
  Turner lists as inherited in the same form or whose first sense is that of an inherited word. In the other words the sounds decide. Rustic words are mostly mispronounced
  Sanskrit and count as borrowed unless their sounds say otherwise.
- **Namesakes.** Turner often lists only one of two Sanskrit words that are spelled alike (*aguru* 'aloe wood', not *aguru*
  'not heavy'). 890 loans whose meaning is far from his were read, and every loan whose source word has a double was compared
  with the double. 98 led to the wrong one.
- **Two rows for the same word.** CDIAL's own Odia rows stay, so a word can stand twice under its entry, once from each
  book. Other sources do the same.
- **DSAL's entries are not the printed articles.** It repeats an article for each spelling that the book prints in
  brackets, 12,290 times. Such a row is a variant of the first spelling (10,898 rows), or another word with the same
  meaning, and then `Notes` has "= …" (1,783).
- **"See X"** makes a word a variant of X only if it is another spelling or form of it. Otherwise it takes the meaning of X.
  About 3,000 of 29,000 references lead to a spelling that several words share; the sense number, the word class, the mark
  and the source word choose between them.
- **Meanings** are the book's own English, without numbers, references and the names of sources. 599 words that it defines
  in Odia only have a translation, and `Notes` says so. Where the book only calls a word a form of another one ("the
  causative form of *Dābibā*"), the remark stands in `Notes` and the meaning is made from that word: 'to cause to press
  down'. 357 rows have no meaning, nearly all because they only refer to a word that has no entry.
- **Repairs** stand in tables with the reason for each: 2,989 headwords, 1,354 pronunciations, 2,244 places in the English,
  and 5,693 misspelled, divided or glued English words wherever they occur. They rest on the scans, on the romanised headword
  and on Sanskrit dictionaries. A misprint of the book itself is corrected only where the alphabetical order, the romanisation
  or the source word shows it.
- **Left out** are the synonyms in Bengali, Hindi and other languages, which are no Odia words, the definitions in Odia and
  the quotations. `citations.csv.gz` has the 176 works that 14,212 words are quoted from.

## Languages and dialects

No new language. 133 words that the book gives to Bhatri stand under that language, and 109 that it gives to Laria under
Chhattisgarhi. 33 dialects are new in `cldf/dialects.csv`, with coordinates from GeoNames. *Garhjat*, the former hill
states, has no point.

## Quality

- Five random rounds, 101 entries together, were compared with the page images. Two entries had an error that matters, and
  each was repaired together with all others of its kind. The last round has none (`sample-review.csv`).
- Of 70 links drawn at random none was wrong.
- The Odia and the roman headword were compared by program in every entry. The 15,293 that disagree were settled one by one or
  by rules that were read through.
- The whole English text was compared with the machine text of the scans. Words that no other dictionary of Jambu has, words
  divided at a line end and words that differ from a commoner one by a letter were read.
- Whole classes of rows were read: meanings made only of a remark, of function words or of one or two letters, references that
  several words could answer, words that share an entry, loans far from Turner's meaning, and source words with a part that no
  Sanskrit dictionary has.
- The importer refuses a table row whose entry or text it does not find.

## Build and tests

All stages of `make all` were run on main at `48197683` with and without this source, and the tables compared row by row.
Those without it are, byte for byte, the tables that main has since #113 (`b72122b4`).

- **Words and links.** `forms.csv` grows from 1,940,276 to 2,104,669 rows and `edges.csv` from 1,116,447 to 1,165,305.
  All 164,393 new words and 48,858 new links are this source's; no word, link or address of another source changes.
  Every link arrives with the relation it should have: 32,149 variants, 9,791 borrowed, 5,901 inherited and 1,017
  derived. Odia grows from 7,653 to 171,804 words.
- **Meanings.** 51,016 of the new words are linked to a concept, and ten concepts are new. `concepts.py` judges an ambiguous
  gloss by similar words of all sources, and so 102 words of other sources change. Most changes are for the better or
  make no difference: Juang *acha-kuri* 'well, lit. having done well' loses the concept WELL (of water), and 'a young, small
  fish' gets YOUNG. Some are for the worse: the Middle Persian verbs for 'to let pass, lead' go to the metal.
- **Sound changes.** 8,811 derivations are new. Those of 29 older Odia words come out differently, 13 of them closer to the
  word and 9 farther from it, because `derive.py` tells verbs from nouns by the meanings of all words of the language under
  an entry.
- **Dates.** 15,234 words get a date from the works that quote them or the word that they are a spelling of.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **A second run** of the importer on the new tables gives the same files.
- **Sizes.** `forms.csv` grows from 371 to 410 MB and `form-identities.csv` from 388 to 426 MB, both in Git LFS.
  `form-id-aliases.csv` does not grow.
- **Site.** The builder of the site's database (jambu at `5e02ca8`) takes all the words, in four minutes. Packed, it comes to
  167 MB (154 without this source), of which a visit reads 0.18 MB at the start, and the finished site grows from 898 to
  932 MB. In a local copy the page of the source, the Odia page and the pages of single words show what the tables have.

The whole test suite passes on these tables: 5,760 tests, 97 of them this source's. 30 are skipped that need a book or a
setting that the repository does not have.

`make check-sources` passes, and `profile_policy.py check` reports no violation.

## Origins added on 2 January 2027

Of the 132,244 headwords (the other rows are variants) the importer links 16,708. Claude Opus 5.6 went through the rest and gave 58,996
an origin. The links are in `data/other/forms/etymologies/20261231-praharaj-odia.csv`, behind the importer's own; the
[package README](../data/other/forms/raw_data/praharaj_odia_1931/README.md#origins-added-later) explains the columns.

| | words | of these | lead to |
|---|---:|---|---|
| expressions of several words | 38,793 | 35,669 with a link to each word, 3,124 of which only one word is known | words of the book |
| words written together | 7,353 | 5,833 divided into their words, 1,519 traced to the longer word in them | words of the book |
| formed from another headword, or another form of it | 10,217 | 3,975 derived, 4,241 other forms, 1,319 inherited and 667 borrowed like the other form | words of the book, or the origin of the other form |
| simple words | 2,620 | 1,441 inherited, 329 borrowed, 837 derived from an older word | CDIAL |
| single words from two lists of word families | 13 | | CDIAL |

449 of them are marked `uncertain`: 302 inherited, 97 derived and 50 borrowed ones.

### How they were found

- **Expressions** were divided at their spaces. Each word was looked up among the headwords, also in its inflected forms, and where several
  headwords are spelled alike, the meaning, the word class and the loan mark chose between them. An expression of which only a general
  verb ("to do", "to become") or a particle is known has no link.
- **Words written together** were divided into two headwords by a program that was trained on the expressions and then on 420 divisions
  judged by hand. An ending such as *-paṇa* '-ness' is no word: the whole is `derived` from the rest.
- **Related headwords** were found by a program that learned from the words with a known origin which two headwords are one word. Two forms
  with the same ending are one word. Two forms with different endings are each derived from their own base: *ajiṇā* 'unconquered' comes
  from *jiṇibā* 'to conquer', and not from Sanskrit *ajita*.
- **Simple words** were compared with CDIAL and with the 620,000 linked words of the other Indo-Aryan languages in Jambu. Some 2,980
  proposals were read one by one. Turner's articles decided between entries of the same spelling.
- **Loan or inherited.** A word is a loan if it keeps a sound that inherited Odia words have lost or changed (*k* and *t* between vowels,
  *kṣ*, *pr*), and inherited if it shows such a change. Where no sound decides, the same word in the neighbouring languages does, and
  `Notes` says so.

### How they were checked

Lists that put the doubtful cases together found far more than random samples:

- **Parts of expressions.** Every part whose meaning agrees with none of its expressions was read (1,997), and every place where another
  word of the same spelling fits better (1,037). About 1,260 wrong parts were corrected: *dāra* 'wife' for *-dāra* 'having', *paṇa*
  'wager' for *-paṇa* '-ness', *buṛi* 'twenty cowries' for *buṛi* 'diving'. In the last random sample of 150 expressions some 3% still had a
  wrong part; after that the 984 most doubtful places were read too, and 110 of them corrected.
- **Words written together.** All 2,570 doubtful parts were read and about 900 corrected. Two random samples of 150 hold up at about 96%.
- **Related words.** In the last random samples, 325 words together, 12 were wrong and 39 doubtful. The 12 are corrected. Of the 1,651 pairs
  that were called one word, the 590 whose endings differ were read, and 125 words got their own base.
- **Simple words.** In a random sample of 45 finished links none was wrong. Of the classes that the program itself calls doubtful, only
  what reading confirmed was kept.
- **The book's own origins.** Where Praharaj names the parts of a compound, they were compared with the links: 190 of 5,707 differ, and in
  some 35 of them his were right.
- **Jambu's own word families** (`data/cognate-sets/`) were an outside check. Words that no entry of CDIAL covers had often been led to a
  look-alike here (*luci* 'a thin cake' to *rúci*). Where a family has the word, or is about to get it, the link is left out.
- No link leads in a circle, also together with those of the importer, and every note that names another headword was compared with the
  origin of that headword.

### Changes to the importer's links

A row of this source often joins several words of one spelling, and about 2,190 of the importer's links explain a later sense. Most of these are
mere changes of meaning. The 203 that the neighbouring languages speak against most clearly were read:

- **33 links are replaced** in `links.csv`, because the first sense is another word: *bāḷa* 'hair' (11572, not 9216), *khura* 'razor' (3727, not
  3906), *kuṭa* 'fort' (3500, not 3227). Three more are uncertain and stand in the sidecar.
- *Ghara* 'house' is inherited now, as in CDIAL. *Bāgā* 'reins' and the root *ḍhuṇḍha* 'to search' got a link.

### What stays open

34,227 of the words that this pass left open are learned Sanskrit words, which got a link to Macdonell's dictionary later the same day.
They have [a review of their own](20270102-learned-words-review.md). After that 22,313 headwords are open: 5,683 loans from Sanskrit, 7,132 other loans, mostly from
Persian, Arabic and English, and 9,498 native words, many of them names of plants, animals, castes and places.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The live site's database was not refreshed (gate 13); that belongs to the rebuild too.
- At the import 52,122 rows had a stated origin and no link: words from Persian, Arabic and English, Sanskrit words that CDIAL does not
  have as headwords, compounds, and native words whose named source word does not fit. `origins.csv.gz` has them; the section above says
  which words got an origin since.
