# Molesworth's Marathi dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/molesworth_marathi_1857/README.md); this is the review.

| | |
|---|---|
| Source | J. T. Molesworth, assisted by George and Thomas Candy, *A Dictionary, Maráṭhí and English*, second edition, Bombay 1857; the digital edition of the Digital South Asia Library (DSAL), 920 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `molesworth1857` |
| Installed | `data/other/forms/20261231-molesworth-marathi.csv` (83,349 rows) and `.yaml`, `append_order` 170; its etymology sidecar (316 links) and entry texts (43,884) |
| Package | `data/other/forms/raw_data/molesworth_marathi_1857/` |
| Profile | `conversion/cdial.txt`, as for CDIAL's own Marathi words |
| Tests | `tests/test_molesworth_1857.py` |

## From articles to rows

63,787 articles give a row for their first headword, 18,494 for their other headwords, and 1,068 for words
that are explained inside another word's article. One more entry of DSAL is a line of the article before
it. The audit has every article with DSAL's text, its rows, and the rule by which each link was found.

| rows | |
|---|---:|
| inherited, under a CDIAL entry | 5,724 |
| borrowed from a CDIAL headword | 3,347 |
| linked in the sidecar (136 inherited, 51 borrowed) | 187 |
| other spellings and forms of another row | 17,819 |
| derived from another Marathi word | 8,209 |
| compounds of several Marathi words | 2,700 |
| marked as loanwords, without a link | 17,238 |
| without a link or a loan mark | 28,125 |

## Decisions to review

- **Turner's placing decides.** Molesworth's "from Sanskrit X" agrees with Turner for only about two words of
  three. So a word is linked where CDIAL has the same Marathi word with the same meaning, or where it is
  marked as Sanskrit and is itself a CDIAL headword. About 7,300 of CDIAL's 7,850 Marathi words are in this
  dictionary. A Sanskrit word that Molesworth only names stays in `Etymology`.
- **A loan if either book says so.** S, a Sanskrit word "used in Marathi only by the learned", is borrowed
  even if Turner lists it without a remark. (S), a Sanskrit word "of well-established use", only names the
  origin, so Turner's placing stands. Turner's "←" makes a word a loan as in the rest of Jambu, and 49 words
  stand under the Hindi, Gujarati, Panjabi, Sindhi or Kannada word that he derives them from.
- **H is no loan mark.** The preface says that it only means that Hindustani has the word too.
- **Learned and popular forms.** Where an article has both ("अंजलि … S pop. अंजळी"), the learned form is the loan
  and the popular one the inherited word.
- **Words that Turner has twice.** 125 words have links to two or three CDIAL entries, in his order.
- **Two rows for the same word.** CDIAL's own Marathi rows stay, so a word can stand twice under its entry,
  once from each book. Other sources do the same.
- **"See X"** makes a word a variant of X only if it is another spelling or form of it. A synonym takes the
  meaning of X. An article with several headwords can name several others ("मेजमान, मेजमानी See मेजबान &
  मेजबानी"); then each headword goes with the one that it resembles most. 791 rows say only "see X" or "same as
  X", because X has no article, or several of which none fits better.
- **Links between Marathi words** are made only if every word of the bracket has an article. Which of several
  articles is meant was often decided by reading (`bases.csv`); 610 words stay without such a link.
- **Short meanings.** `Gloss` is made by rule from the first words of each sense. A meaning of one or two
  words keeps the book's bracket ("foot (of a bed, hill, field etc.)"), and where the book has "a light or
  slighting term for the neck", the neck comes first: "neck (light or slighting term)". 1,020 were written by
  hand, mostly because an article speaks about the word, or only names its field ("Weaver's term"), before it
  says what it means, or because a second headword without grammar stands in front of the meaning.
- **Repairs.** Headwords were corrected in 683 articles and the text at 856 places, all against scans of the
  book. The scan used most is a facsimile of 1975, which has lost some dots and has specks that look like dots.
  So all corrected headwords were read twice, and the printing of 1857 decided the doubtful ones. About 120 of
  the headwords are broken or misprinted in the book itself, where the alphabetical order or the sense shows the
  right word. CDIAL took two of these misprints over (10021 *māhar* for *māher*, 5346 *j̈harakṇẽ* for
  *j̈hurakṇẽ*); its own rows are left as they are.
- **Romanisation.** The book has none. `Form` follows Turner's spelling of Marathi: the short *a* only where it
  is said, and च and ज as *ʦ*, *ʣ* or *c*, *j* by the rule of the book. For compounds whose parts no article names,
  the joint was set by reading (2,217 in `joints.csv`).

## Languages and dialects

No new language. Four dialects are new in `cldf/dialects.csv`, after Molesworth's letters C, R, W and N. D.:
Konkan (1,706 rows), Rajapur (978), Wari (249) and North Desh (19). The point for Konkan is the middle of the
coast, and North Desh has none.

## Quality

- Six random samples of 20 articles were compared with the page images. They showed four errors, each corrected
  together with others of its kind. The last two samples have none (`sample-review.csv`).
- Every headword was compared by program with a machine reading of its page image, and the English text with
  machine readings of all three scans. Where they differed, the image was read.
- Turner and the rule for the short *a* agree in 5,392 of the 5,408 words that both books have under one entry.
- Whole classes of rows were read: words that CDIAL has with other English words, references that several
  articles could answer, words inside articles, second spellings, words that do not look like their base, and
  meanings whose first clause is only a remark.
- The importer refuses a decision or a correction whose word or text it does not find.

## Build and tests

All stages of `make all` were run on main at `ccb948df` with and without this source, and the tables compared row
by row.

- **Words and links.** `forms.csv` grows from 1,602,718 to 1,686,067 rows and `edges.csv` from 863,787 to 904,662.
  All 83,349 new words and 40,875 new links are this source's; no word, link or address of another source changes.
  Every link of the installed files arrives with the relation it should have: 17,819 variants, 8,209 to the word
  that a word is derived from, 5,458 to the parts of compounds, 5,991 inherited and 3,398 borrowed. Marathi grows
  from 59,560 to 142,909 words.
- **Meanings.** 25,636 of the new words are linked to a concept; no concept is new. `concepts.py` judges an
  ambiguous gloss by similar words of all sources, and so 26 words of other sources change: 'bark' in four words
  like Magahi *bʰūkal* goes from BARK to BARKING, 'gum' in Marathi *cikat* from GUMS to RESIN, and eight words glossed
  'dull' or 'stamp' lose their concept.
- **Sound changes.** 8,478 derivations are new. Those of 39 older Marathi words come out differently, 26 of them closer
  to the word, because `derive.py` tells verbs from nouns by the meanings of all words of the language under an entry.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **A second run** of the importer on the new tables gives the same rows, links and texts. In the audit 16 articles
  list other candidates, because these tables have loans of Turner's that the committed ones lack.
- **Sizes.** `form-source-keys.csv` comes to 73 MB and `form-id-aliases.csv` to 71 MB (68 and 67 without this
  source). They are not in Git LFS, and GitHub refuses a file above 100 MB.
- **Site.** The builder of the site's database (jambu at `39124e6f`) takes all the words, in eight minutes. Packed, it
  comes to 124.8 MB, of which a visit reads 0.16 MB at the start. In a local copy the page of the source, the Marathi
  page, now with more words than any other language, and the pages of single words show what the tables have.

The whole test suite passes on these tables: 4,702 tests, 155 of them this source's, and 30 are skipped that need a book
or a setting that the repository does not have. On the committed tables five tests fail on main at `ccb948df`, because they
compare its newest links with older tables (`test_beine_bhatri.py`, `test_census_nepal.py`, `test_gondi_beine.py`,
`test_ia_dravidian.py`, `test_western_surveys_2026.py`). They pass on the new ones.

`make check-sources` passes, and `profile_policy.py check` reports no violation.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Only the hand-edited `dialects.csv` and
  `sources.bib` are changed.
- The live site's database was not refreshed (gate 13); that belongs to the rebuild too.
- Words from Persian, Arabic, Portuguese, Turkish, Kannada and English, and Sanskrit words that CDIAL does not
  have as headwords, have a loan tag and no link.
