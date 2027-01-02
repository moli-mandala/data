# Steingass, *A Comprehensive Persian-English Dictionary* (1892)

Francis Joseph Steingass, *A Comprehensive Persian-English Dictionary, Including the Arabic Words and Phrases to Be
Met with in Persian Literature. Being Johnson and Richardson's Persian, Arabic, and English Dictionary, Revised,
Enlarged, and Entirely Reconstructed* (London, 1892; viii, 1539 pages). Citation key `steingass1892`.

It is in Jambu above all as the source of loans: most Persian and Arabic words of the languages of South Asia came
through the Persian that this book describes.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/steingass/>, 1,539 pages saved on 1 January 2027 and used with permission
  via the SARVA project. The book is in the public domain. `articles.jsonl.xz` has every article as DSAL gives it;
  the site's pages are not in this repository.
- **Print:** four scans at archive.org (`print.scans` in `manifest.json`). They show later impressions, which have the
  same pages as the first edition. Page images were read in the one of 1973.
- **Included:** the whole dictionary, pages 1–1539: every headword with its other spellings, and every further word
  that the book explains inside an article.
- **Excluded:** the preface, which was read for the marks and the sounds. The 21,529 phrases of several words have no
  row of their own; they stand in the full text of their article.

`949/12` is the twelfth article on DSAL's page 949. A page of DSAL is a printed page, but an article that runs over a
page break stands on the page where it ends, and cites both pages.

**Why all of it.** Most of the 82,160 words may never be the source of a loan. They are in because a word that is
looked up for one language is needed for the next one too, because a loan can only be given to the right one of several
like-spelled words if all of them are there, and because the whole book adds no more than 4% to Jambu's rows.

## Files

| file | what it is |
|---|---|
| `extract.py`, `pages.csv`, `articles.jsonl.xz` | cuts the saved pages into articles and applies the corrections; the checksums of the pages, and on which page their first article begins; the articles |
| `script.py` | one shape for each Persian letter, and how well a roman form fits a Persian spelling |
| `parse.py` | splits an article into its words, spellings, remarks, meanings and phrases |
| `entries.py` | the words of the dictionary, and what the remarks on them say |
| `describe.py` | short meanings and article texts |
| `relate.py`, `compounds.py` | find the words that a word comes from, is a form of, or is made of |
| `profiles.py` | writes the sound profile |
| `rows.py`, `outputs.py`, `import_source.py` | make the rows; write the files; the command |
| `audit.jsonl.gz` | every article: its words and rows, what the book says on their origin, its corrections, and words that a remark names but the book does not have |
| `manifest.json` | counts, checksums, scope and the rounds of review |
| `sample.csv`, `sample-review.csv` | the last random sample and its review |

```sh
make ingest SOURCE=20270101-steingass-persian
```

writes the rows and the article texts in less than a minute. It needs neither the network nor any other table.

### The tables

What was decided by reading stands in these tables. A place like `1516.4:2` in them is the second part of article
1516/4; `500.22:1b` is the second word that was found in the first part of article 500/22. The importer stops if a
correction does not fit its article or a table names a word that is not there.

| table | rows | what it holds |
|---|---:|---|
| `headword_corrections.csv` | 1,887 | spellings of headwords: 886 roman, 1,001 Persian, each with its reason |
| `corrections.csv` | 706 | passages of DSAL's text: `Find` becomes `Replace`; `Printed` says `so` for the 207 that are misprints of the book itself |
| `unprinted.csv` | 59 | headwords that the book prints in Persian letters alone, with a roman spelling. `Vowels_Known` is `no` for 40 rare words whose vowels are a guess; they are tagged `uncertain` |
| `splits.csv` | 84 | words of other origin that the book runs together in one article without a sign (*bāshā* 'being', 'pasha' and 'hawk') |
| `glosses.csv` | 95 | short meanings written by hand, and words that take the meaning of another one |
| `relations.csv` | 1,313 | which word a remark means (119), of which word an article "= X" is another form (99), and the parts of a compound (1,095), where the rules go wrong |
| `members.csv` | 427 | which of several like-spelled words is usually meant as the first or last part of a compound |

## From articles to rows

| `Entry_Key` | rows | what it is |
|---|---:|---|
| `steingass1892:p<page>:e<number>` | 69,888 | the first spelling of a headword |
| `…:word:<part>` | 11,151 | a further word in the same article: 10,344 that are written with the same letters, and 807 that are formed from the headword |
| `…:homonym:<part><letter>` | 1,121 | a word of the same spelling and another origin |
| `…:variant:<n>` | 7,845 | another spelling of the same word |
| `…:alternate:<n>` | 1,298 | another word that the book gives the same article and meaning |
| `…:form:<n>` | 541 | another form that an article names: a plural, a feminine |
| | **91,844** | |

- **One article, several words.** The book puts words that are written with the same letters into one article:
  *milk*, *malik* 'king', *malak* 'angel', *mulk*. Each has its own row, and so has a word that the book tells from
  the one before by a remark on its origin, "(pl. of *kumm*) sleeves". A phrase goes to the one of them whose meanings
  it shares.
- **Articles that only point elsewhere** ("= X, q.v.", "see X", "and —" for the article that follows) take the meaning
  of the word they name. An article that says no more than "= X" is a second form of X if the two are alike, and
  otherwise a word of its own with the note "= X".
- **Short meanings** (`Gloss`) are the first meanings in the words of Steingass, as many as fit in 80 characters. 123
  are longer than 110, because their first meaning is one long explanation. Seven words have none: the word they name
  is not in the book.
- **Full articles** are `definition` texts (15,270) where they say more than the short meaning. The phrases of a word
  are a second text (`usage`, 7,492).

## Columns

- `Form` is the roman spelling of the book; `Native` the Persian one. Where *s* and *h* are two letters (سه) and not
  *sh*, the book puts a low stroke between them, on its first 62 pages a hyphen; here it is always *sˌh*.
- `Etymology` has what the book says on the origin of a word, with its abbreviations written out. "partly or perhaps
  Arabic" stands for the small *a* that the book puts before words with an Arabic element, or common to both
  languages.
- `Notes` has "= X" for a word of the same meaning, literal meanings ("lit."), remarks on use, and the misprint where
  the form itself was corrected.
- `Tags`: the loan tags; `compound`, `multiword-expression`; `pl`, `f`, `impv` and the like for forms of another
  word; `colloquial` for what the book calls a modern colloquialism; `verb` for infinitives; `uncertain`. The book gives
  no word classes.
- `Link_Source` says who made the link of a row. It is empty where the book itself names the word (14,829 links), and
  `claude-opus-5-6` where this import found it (18,991, the parts of compounds).

## Sounds

`conversion/steingass-persian.txt` reads Steingass's transcription; `profiles.py` writes it.

- The letters that Persian speaks alike are one sound, as in the Persian words of Platts's dictionary: ث ص س *s*,
  ذ ز ض ظ *z*, ط ت *t*, ح ہ *h*.
- *e* and *o* are the long vowels of older Persian (*sher* 'lion', *roz* 'day') and written *ē*, *ō*. *á* is the long
  *ā* that Arabic writes with ى.
- The silent *w* of *ḵẖẉāb* 'sleep' is left out: *xāb*. ʻ is *ʿ*; hamza stays beside a consonant only.

## Loanwords

- A capital letter before an article names the language of the word: A Arabic, T Turkish, G Greek, H Hindi, M
  Mongolian, and a few others. Such a word is tagged `loanword` with the language: 39,174 rows, of which 38,021 are
  Arabic. A word that is formed in Persian from such a word is not.
- A bracket can name the language too ("m.c. from Fr. or E."); then the word has the tags of both. "G." is Greek, but
  German in words that the book calls modern (*grāf* 'count').
- A word marked Arabic that the book derives from a Persian one (*fīl* 'elephant' from *pīl*, *jauhar* 'jewel' from
  *gohar*) is `borrowed` from it: 133 words, which were all read.
- "(S. *X*)" names a Sanskrit cognate and no source. It stays in `Etymology` as it is.

## Links between words of this dictionary

A row has at most one kind of relation.

| | rows |
|---|---:|
| borrowed from another word of the book | 133 |
| another form of a word | 9,432 |
| formed from one word: plurals, feminines, diminutives, nouns in *-ī* | 7,320 |
| made of two or more words | 16,935 |
| no link: marked as foreign | 30,576 |
| no link: no origin given | 27,448 |

- **Remarks of the book** ("pl. of *ḥadīs̤*", "for *X*", "from *X*", "imp. of *X*") are links. Where a remark fits
  several like-spelled words, the meaning decides, and then the nearest article.
- **Compounds are linked by this project.** The book does not say what *pīl-pāya* or *zard-chūl* are made of, so
  `Link_Source` names the version of Claude that wrote the rules and did the reading. The parts are looked up by their
  roman and Persian spelling. Where a part can be several words, the one is taken whose meaning
  shares a telling word with the compound's, or else the usual one.

## DSAL's text against the print

- **Headwords.** The Persian and the roman spelling of every headword were compared by program, and the places where
  they disagree read on the page images or settled by the order of the alphabet.
- **Text.** All 1,025,000 words were compared with the machine-read text of four scans, and then the 706,000 English
  ones a second time. Every difference that could be an error was read.
- **Left as they are:** old spellings and names of plants and animals, and mistakes of the book that hide nothing.

## Reviews

Claude (Opus 5.6) read the articles, compared them with the page images, and made the decisions and the reviews.

- Four random samples of 40 articles had 1, 4, 1 and 0 material errors. After each error all words of its kind were
  read (`seeded_sample_history` in the manifest).
- Whole classes of rows were read, because samples miss rare errors: the 11,200 compounds with a part that several words
  spell alike, 1,800 with a short or rare part, all loans inside the dictionary, and the 855 articles that say only
  "= X".
- **Compounds are the weakest part.** In a last random sample of 150, two had a wrong part. So about one compound in 75
  may still lead to a wrong word, mostly to one that is spelled alike.
- `tests/test_steingass_1892.py` checks the installed files, the tables of decisions, and the parser on short pieces of
  text.

## Not done

- Words that are formed with an ending and printed without a hyphen (*tābistānī* 'of summer') have no link to their
  base unless the book names it.
- The Persian words are not linked to Proto-Iranian or Indo-Iranian entries.
