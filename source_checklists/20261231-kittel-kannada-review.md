# Kittel's Kannada dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/kittel_kannada_1968/README.md); this is the review.

| | |
|---|---|
| Source | F. Kittel, *Kannada-English Dictionary*, revised and enlarged by M. Mariappa Bhat, 4 volumes, Madras 1968–1971; the digital edition of the Digital South Asia Library (DSAL), 1,781 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `kittel1968` |
| Installed | `data/other/forms/20261231-kittel-kannada.csv` (90,232 rows) and `.yaml`, `append_order` 126 |
| Package | `data/other/forms/raw_data/kittel_kannada_1968/` |
| Profile | `conversion/kittel-kannada.txt`, new |
| Tests | `tests/test_kittel_1968.py` |

Jambu's other Kannada dictionary, KEED (`uchida-rajapurohit2018`), is another book. Kittel's is the older and larger one:
63,439 entries, of which about 17,600 are in KEED too with the same meaning. About 39,400 have a spelling that no Kannada
word of Jambu had.

## From entries to rows

| rows | |
|---|---:|
| entries | 63,419 |
| compounds printed under an entry | 23,751 |
| other spellings that have no entry | 1,858 |
| participles, plurals and cases that the book prints as whole words | 945 |
| forms with a meaning of their own | 259 |

Twenty entries give no row: three are signs without a sound of their own, and 17 only say where words with a certain syllable
are to be sought. 3,442 compounds are in the audit only, because they have no meaning in the book, are sentences, or have an
entry of their own.

| links | rows |
|---|---:|
| under an entry of DEDR | 6,556 |
| under a loan set of DBIA or of DEDR's appendix | 301 |
| borrowed from a headword of CDIAL | 9,868 |
| borrowed from a word that CDIAL lacks | 149 |
| other spelling or form of another row | 16,558 |
| formed from other rows | 25,077 |
| none | 31,723 |

## Decisions to review

- **The size of the type decides what is a loan.** Kittel prints native words in large type, and Sanskrit words, Tadbhavas
  and other foreign words in small type. DSAL's text has lost this. A program read it from the page images: 18,500 entries
  are native and 44,939 are not. Small type gives the tag `loanword`, whether or not a source is known.
- **DEDR before Kittel.** Kittel wrote long before Burrow and Emeneau, so all links are Jambu's own work. What DEDR lists goes
  before his opinion: `jōḷa` 'millet' stands under DEDR 2896 although he calls it a Tadbhava of *yavanāla*. His opinion stays in
  `Etymology`, and such words have no `loanword`.
- **One link in each row.** A word's own origin goes first. Otherwise it hangs on the word that it is a spelling or form of, or
  on the words that it is made from. So 76% of the native entries reach an older word, and 29% of the others.
- **"=" does not always mean the same word.** Between learned Sanskrit words it often only joins synonyms. Two words that it
  joins are taken as one if their sounds agree; 478 pairs were decided by hand.
- **Loans go to Turner's headword,** whichever language passed them on, as in data PR 49. Verbs in `-isu` go to the Sanskrit
  verb where he has it. Agent nouns, abstract nouns, participles, gerundives and derivatives with vr̥ddhi are not linked to the
  simpler word that he has instead.
- **Words that came through Marathi or Hindustani** go to Turner's headword too, if he has the word that Kittel names:
  `aṭhara` '18', from Marathi *aṭharā*, is under 946 *aṣṭā́daśa*. Persian, Arabic and English words lead to the record that Jambu
  has of them in another loan source, such as Hindi *sipāhī* for `sipāyi` 'soldier'. Such rows have no `loan:Sanskrit`, and the
  column `Evidence` of `links.tsv` begins with the word that Kannada took over. 528 links were added on 2027-01-01 in this way
  and by reading once more the words that had none.
- **Homonyms go by their meaning.** Turner has several entries for many Sanskrit words, so a Tadbhava does not always take the
  link of the word that Kittel names: `karaga` 'water-jar' is under 2781 'water vessel', its source `karaka` under 2782 'hail'.
  A word with the meanings of two homonyms goes to the one of its first meaning, unless KEED's link to the other one fits too.
- **KEED's wrong numbers.** Some 30 DEDR numbers that KEED prints belong to another entry (780 for `iṭṭi`, which is 782). Kittel's
  words stand under the right one. KEED's own rows are left as they are.
- **Two rows for one word.** Words that both dictionaries have stay in Jambu twice, once from each book, as with other
  dictionaries of one language.
- **Compounds are rows,** and hang on both of their members. The book gives them in Kannada script only, so their roman spelling
  is made from the script by Kittel's rules.
- **Meanings from another entry.** An entry that only says "= X" or "Tadbhava of X" takes the meaning of X. One that only repeats
  a part of what stands among the compounds of X ("anxiety, etc. see s. X") takes that in full. One that names nothing with a
  meaning takes that of the word that it is a spelling of.
- **Regions.** "My." (Mysore) and the like become a dialect tag only if the word is limited to the region. Where it holds for
  one of several meanings, it is in `Notes`.
- **Quotations are left out,** with proverbs and sentences. Which text is cited for a word, and where, is in `citations.csv.gz`:
  89,625 references to 70 texts and glossaries, all of them in `data/texts/`.
- **Transcription.** Kittel's `r̤` is the letter ಱ and becomes ṟ, his `l̤` is ೞ and becomes ṛ̆. DEDR's `r̤` is the letter ೞ. The vowel
  `ṛi` becomes r̩, as in CDIAL's Sanskrit.
- **Repairs.** About 2,700 places were corrected by hand or by rule: 146 headwords, 308 typing errors in the English, 1,944
  entries and compounds read by eye, and lost signs that the parser puts back. Where DSAL's text was in doubt, the page image
  decided.

## A gap in the build script

`unify_cldf.py` accepted a numbered section of a CDIAL entry as the source of a loan (`id:13574-2`), but not if the entry's
number has a letter (`id:7799q-2`), and dropped such a link without an error. It accepts both now. Two of the new words need it:
`parājita` 'defeated' and `sambādha` 'narrow'.

## Languages and dialects

No new language. Two dialects are new in `cldf/dialects.csv`: Mangalore (33 rows) and the Bēḍas, a community of fowlers near
Dharwar (66 rows). The point for the Bēḍas is the town of Dharwar. Mysore (14,146) and the Southern Maratha country (1,235)
were there already from KEED.

## Quality

- Eight random samples, 180 rows, were compared field by field with the images of the printed pages. The first seven had eight
  material errors. Each kind of error was repaired in the whole book. The last sample has 0/20 (`sample-review.csv`).
- 34 links drawn at random were read again, without an error.
- The English words of every entry were compared with those of its rows, and so were all 16,523 numbered meanings. Some 60 short
  entries got the full meaning that stands elsewhere in the book, and some 330 rows a small lost part, such as "R. Br." or "(one)".
- Some 1,900 words whose meaning differs from the first meaning of the word that they hang on were read. About 110 hung on the
  wrong one of two words that are spelled alike (`kēru` 'wall' on `kēr` 'marking-nut tree') and were moved.
- The book often names a language once for several words ("Te. ಅಲುಗು, to be angry; ಅಲಕೆ, anger"). The words after the first were
  missing in some 700 rows and have been added. All of these rows were read.
- Of the entries that only name another word of the book, 70 had no meaning and have one now (`mana` 'mind'), and six had taken
  the wrong part of the other word's meanings (`accari` 'wonder' had 'a man who wonders').
- Lists of meanings that consist of function words, end in the middle or begin with a mark showed some 30 that held only a remark
  of the book ('common' from "common Tadbhava of X") or had lost a word. They were repaired.
- The importer refuses a decision or a correction whose word or text it does not find.
- No person has checked the links, and the type size is read by program: a wrong one makes a native word look like a loan, or
  the reverse. The check of the least certain lines found 18 of them.

## Meanings of older words

`concepts.py` links a meaning to Concepticon by its English words, and decides an ambiguous one ('fat', 'wood') by similar
words of all sources, so a large dictionary also moves older words. In the first trial build 146 of them moved, and 18 words
for 'fat', such as Ashkun *śikā́*, went from the substance to 'obese'. Nine clue words more in the hand-edited
`gloss_homonyms.tsv` (for 'fat', 'wood' and 'second') repair that, and also some 55 words for 'fat' that were wrong before,
such as Gondi *koṛvinj*. In the final build 191 older words change, most of them for the better: "A dog" and "A surname"
had no meaning until now. Some 20 change for the worse, among them four words for 'wind' that look like Kannada `muri` 'to
wind' (Tagin *duri*).

The links added on 2027-01-01 would have moved four older words for 'leave, holiday', such as Hindi *chuṭṭī*, to the verb 'to
leave'. Four clue words more for 'leave' prevent that. They also take the verb away from Tamil *viṭai* 'leave, permission',
Malayalam *viṭuti* and Marathi *mokḷīk*, which had it wrongly.

## Build and tests

All stages of `make all` were run on main at `8731951d` with and without the first version of this source (90,243 rows), and the
tables compared row by row.

- **Words and links.** `forms.csv` grows from 1,686,233 to 1,776,476 rows and `edges.csv` from 904,966 to 982,372. All 90,243
  new words and 77,406 new links are this source's, and no word, link or address of another source changes. Each of the
  57,991 references in the source file arrives. Kannada grows from 57,223 to 147,466 words.
- **Dates.** 49,029 of the new words get a year from the texts that the book cites for them.
- **Meanings.** 33,116 of the new words are linked to a concept.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **Sizes.** `form-source-keys.csv` grows from 73.1 to 77.9 MB and `form-id-aliases.csv` from 71.0 to 75.1 MB. They are not in
  Git LFS, and GitHub refuses a file above 100 MB.
- **With the newest main** (`16e31007`, which has the corrected words of Turner's CDIAL and the loans in the Munda lists) the
  corrected version was built as far as the alignments. All its rows and links arrive there too. The tables have 1,887,597 words,
  and the two files come to 84.5 and 80.4 MB.

- **The changes of 2027-01-01** (528 links, comparisons, meanings, members of compounds) were built as far as the alignments on top
  of the tables that main at `41133c10` gives. Two rows are new and 1,516 change, all of them this source's. All links arrive, and
  no word, link or address of another source changes, apart from the three words for 'leave' above.

The whole test suite passes with this source: 4,773 tests on the committed tables and 4,780 on the rebuilt ones with main at
`8731951d`, and 5,135 on the committed tables with main at `0b157cf3`. Some 30 to 40 tests are skipped, because they need a
book that the repository does not have. The corrected version passes its own tests on the tables built with main at `16e31007`, and the version of 2027-01-01 those on
the tables built on top of `41133c10`. `make check-sources` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/`, the generated checklist, `source_checklists/manifest.json` and `cldf/references.csv` are left to
  the next rebuild. Only the hand-edited `dialects.csv` and `sources.bib` are changed.
- The browser database was not refreshed (gate 13); that belongs to the rebuild too.
- Some 1,850 loans beside which Kittel puts a word of Marathi, Hindustani or another living language lead to no older word,
  because none was found for them in Turner or among the records of Jambu's other loan sources. The same holds for the many
  Sanskrit compounds and derivatives that Turner does not list.
