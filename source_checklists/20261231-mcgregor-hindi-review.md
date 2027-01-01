# McGregor's *Oxford Hindi-English Dictionary* (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/mcgregor_hindi_1993/README.md) explains the files and how an article is read;
this is the review.

| | |
|---|---|
| Source | R. S. McGregor, *The Oxford Hindi-English Dictionary*, Oxford and Delhi: Oxford University Press, 1993; the digital edition of Digital Dictionaries of South Asia (DSAL), 1,083 pages copied on 2026-12-31 |
| Permission | via the SARVA project. DSAL states that all rights are reserved; the page copies are not redistributed |
| Citation key | `mcgregor` |
| Installed | `data/other/forms/20261231-mcgregor-hindi.csv` (63,724 rows) and `.yaml`, `append_order` 138; its entry texts (782 examples of use) |
| Package | `data/other/forms/raw_data/mcgregor_hindi_1993/` |
| Profile | `conversion/mcgregor-hindi.txt`, new |
| Tests | `tests/test_mcgregor_1993.py` |

## From articles to rows

DSAL's text has 34,975 articles with 28,066 phrases, compounds, derived words and examples inside them. All but three of
the articles have a row, and 26,618 of the words inside them. 571 of these words also stand in another article and share its
row, 782 are examples of use and went to the entry texts, 84 only repeat the headword, 10 are treated elsewhere, and DSAL's
text has lost one. The audit has every article with its words, its rows, and where its etymology leads or why it
leads nowhere.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,658 |
| borrowed from Sanskrit, linked to a CDIAL entry | 4,008 |
| other spellings and wordings of another row | 4,616 |
| derived from another word of the book (372 from two) | 32,487 |
| marked as loanwords, without a link | 11,716 |
| without a link or a loan mark | 5,239 |

60,035 rows are Hindi-Urdu, 2,188 Braj, 1,216 Old Awadhi and 285 Old Hindi.

## Decisions to review

- **The links are the book's own.** McGregor names the source of 28,468 headwords, mostly after Turner, with Turner's numbers
  for homonyms. Such a word is linked where Turner has the named word as a headword. 7,431 words have no link because
  Turner lacks it; most of them are learned loans from Sanskrit.
- **"cf." and "conn."** These compare and do not derive, so the word is linked only if Turner has the same Hindi word under
  that entry (658 of 1,789).
- **Homonyms and near spellings.** 632 words were decided by hand in `etyma.csv`: for 292 the meaning shows which of several
  headwords is meant, for 203 Turner has the word with another ending or prefix, and 134 only sound like Turner's headword and
  have no link. Another 679 decisions, in `bases.csv`, say which Hindi word a bracket means.
- **Loans from Sanskrit.** Every word marked `[S.]` is a loan, also where Turner has an inherited Hindi word beside it.
- **Persian, Arabic, English and other loans** are tagged and have no link, because Jambu has no entries for their sources.
- **Phrases are rows.** 14,418 phrases have a row of their own, because the book explains them as it explains words. They
  are tagged `multiword-expression` and derived from their headword. A phrase that stands under both of its words is one row.
- **Old literature.** What the book labels as Braj, Awadhi or early Hindi literature is filed under Braj, Old Awadhi and Old
  Hindi. A word with two labels has a row in each language.
- **Regions.** The seven regional labels are dialects without coordinates, because the book gives no places.
- **Meanings of references.** Where the book says "= X", "id." or "see X", the row has the meaning of X. It is linked as
  another form of X only if the two are spellings of one word.
- **526 rows have no meaning.** The book gives only their word class, as with *beizzatī* under *beizzat*.
- **Two rows for the same word.** CDIAL's own Hindi rows stay, so a word that both books have stands twice under its entry.
  Other sources do the same.
- **The table of ambiguous English words.** The build decides from similar words which meaning of "light" or "whistle" is
  meant, so a large dictionary moves older words too. 241 would have changed their concept because of this one, and all
  were read. Many became right (*lean*, *blow*, *shoot*), but 91 lost "whistle". `gloss_homonyms.tsv` therefore gets
  "whistle" and clues for ten other words; a bare "light" now means "not heavy", and a bare "cane" rattan. With these lines
  300 older words change, about 200 of them survey words glossed only "light". Seen and left: five words glossed
  "Grandmother (Paternal)" keep only GRANDMOTHER, and Tamil *carācaṉam* 'bow' goes to GREET.
- **The word list of 2023.** `20230403-arora` cites McGregor for one word. `audit_source_ingestions.py` counted the whole
  dictionary for it, so the key was taken from its list.

## Quality

- **No printed page to compare with.** DSAL has images of the front matter only. The digital text was therefore compared with
  itself and with other books, and 2,258 places were repaired: 725 lost or wrong signs and words, 988 typing slips and 545
  headwords. Each table gives the place and the reason.
  - Devanagari and transliteration of every word, letter by letter. Where a headword's two spellings disagree, the
    alphabetical order of the articles shows that the transliteration is nearly always right.
  - The Devanagari words against McGregor's headwords, Platts's dictionary and word counts of modern Hindi.
  - The Sanskrit words against every word that Turner prints.
  - The English words against the meanings of all other sources in Jambu, and every word of an article against its rows.
  - The phrases against those of Platts.
- **Samples.** 240 words in random samples were read field by field against DSAL's text, and none was wrong. The
  last 40 are in `sample-review.csv`.
- **Whole classes of rows were read**: rows without a meaning or a word class, meanings that begin with a sign or a label,
  homonyms, references, links between words whose meanings share no word, and every link that a change of the rules touched.
- The tests run short articles in the style of the book through the whole import and check 76 real rows one by one. They
  found some twenty more faults, and eight compounds that had no row because the book prints a number before them.
- The importer refuses a repair whose text it cannot find exactly once, a repeated key and a link that points nowhere.

## Build and tests

Four full builds (every stage of `make all`, with the real files of Git LFS) end without an error and with an empty
`errors.txt`: main at `0b157cf3` without this source, the same main with it, main at `16e31007` with it, and the last once more
after two repairs that the test suite had asked for. The first two were compared row by row; the tests were run on the third and
the fourth.

- **Words and links.** With this source `forms.csv` grows from 1,797,864 to 1,861,588 rows and `edges.csv` from 984,028 to
  1,031,162. All new rows and links are from this source, and no row or link of another source is lost. In the fourth build all
  63,724 words are there again with 47,141 links (32,115 derived, 744 parts of compounds, 5,658 inherited, 4,616 other spellings,
  4,008 borrowed), and no word has a second, rival origin. Hindi and Urdu grow from 18,625 to 78,660 words.
- **Meanings.** 24,382 of the new words are linked to a concept, and six concepts are new (SOYA, CEASE OR FINISH, RACQUET, FINCH,
  ASHTRAY, DOORKNOB). What the source does to ambiguous meanings of older words is said above.
- **Sound changes and alignments.** The chains now also cover 5,846 Hindi, 535 Braj and 329 Awadhi words of this source. Of the
  Hindi ones 2,157 (37 of 100) come out exactly as they are attested; of the 27,861 Hindi words of other sources it is 19 of 100.
  Alignments and derivations of older words stay as they were.
- **A second run** of the importer on the new tables gives the same files.

The whole test suite (5,298 tests) was run on the tables of the third and of the fourth build.

- On the third, 5,265 tests passed, 30 were skipped and 3 failed. Two of the failures came from this source and were repaired:
  241 rows named two places of the book inside one pair of brackets in `Source`, where a semicolon separates citations, and four
  new labels in `cldf/tags.csv` turned the remarks "slang" and "euphemistic" of 57 older words into tags. Each place now has its
  own citation, and the four labels stand in the notes.
- On the fourth, 5,267 passed, 30 were skipped and 1 failed:
  `tests/test_burushaski_comparisons.py::test_relationship_audit_and_review_sample_are_complete`. It fails on main's own tables
  since pull request 85, and pull request 89 repairs it.

`make check-sources` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/` and the generated checklists are left to the next rebuild, and so is the browser database
  (gate 13).
- Origins that neither the book nor Turner gives. That is separate work on all new dictionaries.
- DSAL lacks pages 192, 817 and 1068, some twenty articles of page 1045 (*stabdh* to *sthagan*, with *strī*), and about a dozen
  other headwords that the book refers to, such as *dīkhnā* and *kabhī*.
