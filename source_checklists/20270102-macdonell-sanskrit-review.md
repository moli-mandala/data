# Macdonell's *A Sanskrit-English Dictionary* (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/macdonell_sanskrit_1893/README.md) explains the files, how an article is read and
who stands behind the links; this is the review.

| | |
|---|---|
| Source | A. A. Macdonell, *A Sanskrit-English Dictionary*, London: Longmans, Green, and Co., 1893; the digital edition of the Cologne Digital Sanskrit Dictionaries, version 2020 |
| Second text | the digital edition of Digital Dictionaries of South Asia (DSAL), typed from the photographic reprint of 1929; 20,741 entries copied on 2027-01-01 |
| Permission | Cologne: CC BY-NC-SA 3.0. DSAL: via the SARVA project. Neither text is redistributed |
| Citation key | `macdonell1893` |
| Installed | `data/other/forms/20270102-macdonell-sanskrit.csv` (60,824 rows) and `.yaml`, `append_order` 240; its entry texts (459 idioms) and a sidecar with the links of 181 roots |
| Package | `data/other/forms/raw_data/macdonell_sanskrit_1893/` |
| Profile | `conversion/macdonell-sanskrit.txt`, new |
| Tests | `tests/test_macdonell_1893.py` |

## Why this dictionary

Turner's *Comparative Dictionary* has the Sanskrit words that live on in the modern languages. The dictionaries of those languages
also have tens of thousands of learned words that came from Sanskrit ready-made, and Jambu had no entry to link them to. Macdonell
has most of them, with accents, a division of every compound and, for many, the kind of text in which they occur. Monier-Williams has
three times as many words; Macdonell's are those that one meets in literature.

## From articles to rows

| rows | |
|---|---:|
| the same word as in Turner, under his entry | 8,415 |
| formed from one other word of the book | 26,717 |
| compounds of two or more words of the book | 22,988 |
| other forms of another word | 591 |
| roots that Turner names only as roots, linked in the sidecar | 181 |
| without a link | 1,932 |

All rows are Sanskrit (`Sk`). 20,647 of the 20,752 articles have a row; the audit says for each of the others why not. 583 forms
have no meaning in the book and 93 only name an inflected form.

## Decisions to review

- **Every compound is a row.** The book prints some 32,000 words inside the articles of others. They are rows with the whole word
  written out, because the modern languages borrowed compounds as they are.
- **Verbs are given as roots**, as in the book, and their combinations as joined forms (*uddhṛ*). Turner lists verbs by the present
  tense, so a root stands under the entry of its present; of several entries the one whose meaning fits.
- **Keys.** `macdonell:<word without accents>-<n>`; the number is always there. Other dictionaries name a loan's source by it.
- **Who stands behind a link** is in `Link_Source`. The book itself derives only 11,182 of the words; for 30,187 it divides the word, and
  which of its words the parts are was worked out; 8,044 links follow Monier-Williams and 8,384 Turner. 884 rest on the words alone.
- **Links between words whose meanings differ.** Turner's entry and the book's word are often the same word with another meaning. Every pair
  without a common English word was read, 1,765 of them twice. Another thread of this project read them a third time for its own loans and named
  39 doubtful ones, of which 38 were changed.
- **Dates.** A word has a date only where the book names one of five Vedic texts. The signs V., E., C. and P. (Vedic, epic, classical,
  Purāṇa) are tags without a year.
- **Two rows for the same word.** Turner's headwords stay, so a word that both books have stands twice under its entry, as with every other
  Sanskrit source.
- **Words without a text.** Macdonell left out most words that only native lexicographers have. The 32 that he marks with an asterisk for
  that reason have the tag `lex`.
- **491 rows have no meaning**, mostly abstract nouns in *-tā* and *-tva*; the column `Etymology` has their base.
- **Changes to shared files.** `cldf/tags.csv` gets `Vedic` (an era), `data/texts/sigla.csv` the five texts, `profile_policy.py` an exception for the
  accents of the book, and the note on `monier-williams1899` in `cldf/sources.bib` a sentence on its use here.

## Quality

- **Two typings compared.** Cologne's and DSAL's texts were typed by different people from the same plates. All differences were decided one by
  one or by classes that were read: 6,193 repairs, with the reason for each.
- **What both texts lack.** The book tells *ś, ṇ, j, c* from *s, n, g, k* by italics alone, and both typings lost them in many names. Comparing
  the names in the explanations with the book's own headwords showed some 90.
- **Samples.** Three random samples of 60 rows were read field by field against both texts. The last one (`sample-review.csv`) had no
  error. One of 130 random links was wrong and two were doubtful.
- **Lists.** The README names the lists that were read in full. They showed about 1,000 faults that samples and tests had passed over.
- The tests run made-up articles through the whole import, check 130 words of the book one by one, and compare every row with the audit, the
  links and the built tables.
- The importer refuses a repair whose text it cannot find, a hand-made line that is no longer needed, a repeated key, a circle of links and a link
  that points nowhere.

## Build and tests

- **Full build.** `make all` ran in two separate clones on main at 75aef947, with and without this dictionary, and the two results were compared
  row by row. All 60,824 rows arrive with every link: 8,415 to the same word of Turner, 772 variants, 26,717 formed from one word and 46,798 to
  the parts of compounds. No older word, meaning or link is changed, added or lost, and `errors.txt` is empty in both.
- **Dates.** 1,341 words get a date from the five Vedic texts that the book names; the column with the number of words of these texts is the only
  thing that changes in `cldf/texts.csv`.
- **Concepts.** An ambiguous English meaning is settled by similar words of all sources, so 30 older words get another concept or none. For the
  better: Nihali *miryā* 'gum (to eat)' is RESIN and no longer GUMS, Prakrit *ṇibʰua* 'hidden, still' QUIET and no longer STILL (CONTINUING),
  and Hindi *anubʰūt* 'perceived, felt' no longer FELT. For the worse: Tamil *pataṭi* 'chaff; bow' is GREET now, and Odia *basibā* 'to sit'
  SET (HEAVENLY BODIES).
- **Size.** The tables grow by 2.4% in rows and `cldf/forms.csv` from 482 to 493 MB. `cldf/edges.csv` grows from 93.9 to 99.9 MB (95.3 MiB), close to
  GitHub's limit of 100 MiB for a file outside Git LFS; data PR 154 stores it in pieces.
- **Tests.** `tests/test_macdonell_1893.py` has 104 tests. Two of them read the built tables and wait for the rebuild; all 104 pass on the trial build. The whole suite was run on the tables of the
  trial build (main at 75aef947 with this source): 7,545 tests passed, 30 were skipped and 5 failed. One of the five was this source's: its new tag
  *Vedic* was missing among the tags of time in `tags.py`; it is there now, and the test passes. The other four (`test_kalasha.py`,
  `test_burushaski_comparisons.py`, `test_slash_alternates.py` and the one on the size of large files) fail in the same way on the tables that main
  builds without this source. Data PRs 151 and 154 mend the last three; PR 146, which is open, mends the first.
- **Second build.** Main has joined some of Turner's entries since then (data PR 157). On a trial build of main at 45f238bd with this source all rows
  arrive again; four words had to follow the joined entries (*pratud*, *śoṣa*, *upaviṣṭa*, *naṣṭa*), and all 104 tests pass.
- `source_meta.py` and `profile_policy.py check` report no error. The importer, run a second time, writes the same files; a test repeats this
  where the archive of the text is present.

## Not done here

- The compiled tables in `cldf/` and the generated checklists are left to the next rebuild, and so is the browser database (gate 13).
- The learned loans of the modern dictionaries are linked to these words in separate work.
- The printed page was not compared.
