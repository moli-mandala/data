# Tulpule and Feldhaus's Old Marathi dictionary (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/tulpule_1999/README.md); this is the review.

| | |
|---|---|
| Source | S. G. Tulpule and Anne Feldhaus, *A Dictionary of Old Marathi*, Mumbai 1999; the digital edition of the Digital South Asia Library (DSAL), 807 pages copied on 2026-12-31 |
| Rights | copyright Anne Feldhaus, all rights reserved; used with permission via the SARVA project. The page copies, the quotations and the Marathi definitions are not redistributed |
| Citation key | `tulpule1999` |
| Installed | `data/other/forms/20270101-tulpule-old-marathi-rest.csv` (16,262 rows) and `.yaml`, `append_order` 193; `20260810-tulpule-old-marathi.csv` (4,704 rows), written anew with the same keys; a sidecar for each (307 and 3 links); `data/other/form_aliases/20270101-tulpule.csv` (14 withdrawn rows) |
| Package | `data/other/forms/raw_data/tulpule_1999/`; the older importer `raw_data/tulpule.py` and its test are gone |
| Profile | `conversion/tulpule-old-marathi.txt` |
| Tests | `tests/test_tulpule_1999.py` |

## From articles to rows

19,879 of the 19,907 articles give a row for their headword, 862 rows are their other spellings, and 225 are
idioms inside the articles, some in two wordings. The other 28 articles say that a word is a misreading of a
text and have no row. The audit has every article with its headword, label, origin and number of rows.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 6,169 |
| borrowed from a CDIAL headword | 2,632 |
| borrowed from a word of Macdonell's, Steingass's or Kittel's dictionary | 1,362 |
| formed from one entry or another word (with the idioms) | 3,851 |
| compounds | 3,349 |
| other spellings of another row | 1,785 |
| linked in the sidecar to a word of another language | 279 |
| linked in the sidecar to one of Jambu's own cognate sets | 37 |
| marked as loanwords, without a link | 58 |
| without a link or a loan mark | 1,444 |

## Decisions to review

- **1,587 older rows are loans now.** The first import put every linked word under its entry as inherited. A word
  like *kautuka* 'a wonder', which keeps *k* and *t* between vowels, is a loan from Sanskrit. 957 older rows lead to
  another entry than before, and 723 are formed from a word and no longer reflexes of it.
- **Turner's placing decides** where he has the same Marathi word with the same meaning, also against the book.
- **The book's word is often a homonym or a synonym.** Its bracket says "Sk. yaṣṭi" for *lāṭhī* 'stick'; Turner has
  *\*laṣṭi*. About 3,900 of the 6,169 inherited words lead to an entry that Claude chose.
- **Learned words with an ending.** *vīrāvẽ* 'bravery' is formed in Marathi, so it is no loan, although *vīra* 'hero'
  is a learned word. A word with a Sanskrit ending of its own is formed from the entry and a loan.
- **Words that Turner lacks** lead to Macdonell's Sanskrit dictionary where it has the very word that the book names
  (1,806 articles), also if Turner has a shorter one: *upādāna* 'material cause' and not *dádāti* 'gives', *gurukula*
  and not its two parts. Turner comes first wherever he has the word itself. 16 Persian and Arabic loans lead to
  Steingass and 10 Kannada ones to Kittel. Loans that none of them has keep only the loan mark, and so do four whose
  Kannada word comes from Marathi, such as *gaḍada* 'dark' (58 in all).
- **Kannada, Persian and Arabic.** 279 words are borrowed from a word that Jambu has from another source. The book
  names the language for most, and Claude found the word. Where the book names Sanskrit for a Persian word
  (*gaja* 'a measure of length', Persian *gaz*), the link says otherwise.
- **The transliteration is the book's**, with *e*, *o*, nasals before stops and a tilde for nasal vowels. DSAL's own
  is made by a program and differs. The first import had DSAL's, so 1,693 older rows are spelled differently now.
- **Repairs.** 115 headwords, 95 places in the text and 222 nasals were put right from the dictionary itself.
  Each has its reason in a table.

## Languages and dialects

No new language or dialect. Old Marathi grows from 4,878 words to 21,126.

## Quality

- Twelve random samples of 40 articles were compared with DSAL's pages. Spelling, grammar and meaning were right in
  all 480. 39 links were wrong or incomplete; they are corrected together with others of their kind
  (`sample-review.csv`).
- Whole classes of rows were read: words with rare sound changes, words on a bare root, compounds with fewer links
  than the book names parts, words without an origin beside linked ones that resemble them, adverbs and pronouns,
  and words that Turner or Molesworth's dictionary put elsewhere. About 2,150 links were corrected that way.
- The 1,765 words that still had no origin were read one by one, and 181 of them got one.
- Last, the sound laws of `sound_laws/` for Old Marathi were run on the inherited words. They give a quarter of the
  6,200 exactly, and 12% of those in the tables of today. The words that keep a sound which the laws change were read:
  24 are learned or formed from a learned word, such as *sajjana* 'good people', and two loans are inherited.
- The importer stops if a correction, a headword or a link names a place that it does not find.

## Build and tests

- All tables were built on main at 969a5d98 with these files: 2,416,956 rows, and each of the 20,966 rows and its links
  arrive. 20,823 rows get a date from the texts that the book cites.
- A build without these files has the same words and links of all other sources. Seven older words get or lose a concept.
- The whole suite on built tables: 7,094 tests passed and three failed. Two of these are about Jambu's own cognate sets
  and were repaired in #140; the third was a test of this source with a wrong expectation.
- After that build, 26 links were changed because of the sound laws. It had links of the same kinds.
- The links to the words of Macdonell, Steingass and Kittel came after it. All tables were built once more with them and
  with Macdonell's dictionary on main at 93e3722d: 2,634,321 rows, and again each row and each link of this source
  arrives. Its tests and those of `Link_Source`, of Macdonell and of Steingass pass on those tables.
- That build also showed eight words that led in a circle through Kannada. They and 16 words of Jambu's newest cognate
  sets were changed after it, to links of the same kinds.
- Two runs of the importer give the same files.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Only the hand-edited `sources.bib` is changed.
- The live site's database was not refreshed; that belongs to the rebuild too.
- No page of the printed book was at hand.
