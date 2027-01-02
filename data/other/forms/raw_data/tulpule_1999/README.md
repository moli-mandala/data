# Tulpule and Feldhaus, *A Dictionary of Old Marathi* (1999)

S. G. Tulpule and Anne Feldhaus, *A Dictionary of Old Marathi* (Mumbai: Popular Prakashan, 1999). Citation key
`tulpule1999`. The dictionary has the words of Marathi inscriptions and books from the eighth to the middle of the
fourteenth century, mostly those that differ from modern Marathi in form or meaning, with quotations.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/tulpule/>, 807 pages copied on 31 December 2026.
- **Rights:** DSAL's page on the dictionary says: "Copyright 1999 by Anne Feldhaus. No part of this material in the
  dictionary may be captured, stored, transmitted, retransmitted, lent, or reproduced in any form or medium without
  the permission of Anne Feldhaus." The text is used with permission via the SARVA project. The pages are not
  redistributed: `pages.tar.xz`, SHA-256 `c2966ef7f770fd9364a1dad828ce71f36535403be61e41c3a402a3f4187896dd`. Without
  them (`--pages` or `$TULPULE_PAGES`) the importer stops and says so.
- **In this repository** are the headwords, the grammar, the origin in square brackets, the English meaning, and the
  places of the texts that the book cites. The quotations and the Marathi definitions are not here; only the repairs
  (`corrections.csv`) have a few words of them, where a typing slip stands between them.
- **Print:** DSAL has no images of the pages. The repairs rest on the dictionary itself and not on the printed book.
- **Included:** the whole dictionary, 19,907 articles. **Excluded:** the front matter, which was read for the signs,
  the abbreviations and the principles of the book.

Jambu had 4,718 rows of the book before, because the first importer (August 2026) kept only the words that it could
link to Turner's dictionary, the CDIAL. This package replaces it.

## Files

| file | what it does or holds |
|---|---|
| `import_tulpule.py` | the command: reads the pages and writes both source files, the sidecars, the audit and the manifest |
| `book.py` | cuts the pages into articles, and an article into headwords, label, origin, senses and idioms |
| `romanise.py` | writes the Devanagari in the transliteration of the printed book |
| `wording.py`, `records.py` | labels into tags, meanings into gloss and notes, and the parts of an article put together |
| `origin.py` | reads the origin in square brackets |
| `corrections.csv` | by hand: 103 repairs of DSAL's text (`Find` → `Replace`, with the reason) |
| `headwords.csv` | by hand: the headwords of 320 articles and idioms, 115 of them misprinted at DSAL, the others phrases and second spellings |
| `nasals.csv` | by hand: 222 words whose nasal the rules would write otherwise |
| `remarks.csv` | by hand: 90 remarks on a meaning by other scholars, which stand in `Notes` |
| `links.csv` | the origin of each of the 19,907 articles, and who decided it |
| `first-file.txt` | the 4,704 keys that stay in the older source file |
| `citations.csv.gz` | 45,075 places that the book cites, by entry, for the dates of the words (made by `../tulpule_citations.py`) |
| `audit.csv.gz` | every article: headword, label, origin, number of senses and idioms, repairs, rows |
| `sample-review.csv`, `manifest.json` | the seeded samples with their verdicts; counts and checksums |

## Articles → audit → rows

| | in the book | what became of them |
|---|---:|---|
| articles | 19,907 | 19,879 have rows; 28 correct a misreading of a text ("w.r. for …"), name no word, and stand in the audit only |
| idioms inside them ("id.") | 210 | a row each |

| row | `Entry_Key` | rows |
|---|---|---:|
| the word of an article, in its first spelling | `tulpule:p<page>:e<number on that page>:v1` | 19,879 |
| its other spellings | `…:v2`, `…:v3` … | 862 |
| an idiom | `…:e<number>:i<n>:v1` | 210 |
| another wording of an idiom | `…:i<n>:v2` | 15 |
| | | **20,966** |

4,704 of them keep their place in `20260810-tulpule-old-marathi.csv`, so that their addresses stay. The other 16,262
are in `20270101-tulpule-old-marathi-rest.csv`. Fourteen rows of the first import are gone: thirteen were halves of
phrases, and one is a misreading of a text. `data/other/form_aliases/20270101-tulpule.csv` leads from their addresses
to the right rows.

## Modelling

- `Form` is the transliteration of the printed book, which DSAL replaced by one made by program. See below.
- `Gloss` has the English meaning, with the numbers of the senses, `(1) …; (2) …`. A label that belongs to one sense
  stands in front of it: "(Mahānubhāva)" is the book's "(M.)", a technical sense of the Mahānubhāva sect. Remarks of
  other scholars ("Kolte: a mountain slope") are in `Notes`. 31 rows have no meaning, because the book gives none.
- An article that only says "See X" has the meaning of X and hangs on it as another spelling (`Variant_Of_Key`).
- Idioms hang on the headword of their article and have the tag `multiword-expression`.
- `Etymology` is the printed bracket, with DSAL's slips put right.
- `Tags`: word class, gender, case and person as the book prints them; `onomatopoeia` and `reduplicated` where the
  bracket says so; `uncertain` where the origin is doubtful (612 rows, in the sidecars as `Status`).
- The settings of the citation key stand in the YAML of the older file.

## Links

The book names the Sanskrit, Prakrit or Kannada word behind most of its headwords, but no dictionary of etymologies.
So each word had to be found in Turner's entries. `links.csv` holds the result for every article:

| `Kind` | in Jambu | articles | named by the book |
|---|---|---:|---:|
| `reflex` | inherited from an entry (`Parameter_ID`) | 6,169 | 2,296 |
| `loan` | borrowed from an entry or from a word of another dictionary (`Borrowed_From_Key`), with its language, such as `loan:Sanskrit` | 3,994 | 3,341 |
| `formed` | formed from one of them with a prefix or an ending (`Derivation_Parent_Keys`) | 3,197 | 1,146 |
| `parts` | a compound of two or more of them | 3,130 | 1,974 |
| `own` | formed from other headwords of this book | 663 | 64 |
| `variant` | another spelling or an abbreviation of a headword of this book | 908 | 825 |
| `word`, `words` | borrowed from a Kannada, Persian, Arabic, Telugu or other word that Jambu has (in the sidecars) | 279 | |
| `set` | in one of Jambu's own cognate sets (`data/cognate-sets/`), since no entry has the word (in the sidecars) | 37 | 8 |
| `none` | read and left without a link: the book's origin cannot be right, or no entry has it | 154 | |
| empty | no origin is known | 1,348 | |
| `misreading` | no word | 28 | |

- **Who made a link** stands in `Basis`: `book`, `spelling` (its list "cf.") and `see` ("See X") are the book's own
  statement. `Turner` (he lists the Marathi word there), `read` and `like` (as another word of the book) are the work
  of Claude Opus 5.6. In the source files `Link_Source` says the same: `tulpule1999[p. 502, entry 13]`, or
  `CDIAL[9450];claude-opus-5-6`, or `steingass1892[p. 291];claude-opus-5-6`.
- **Turner goes first.** Where he lists the Marathi or Old Marathi word in another entry than the one that the book
  names, his entry counts: *jūjha* 'battle' comes from *yudhyatē* 'fights' and not from *yuddha*, *cāsa* 'furrow' from
  *\*carṣa* and not from *sītā*. The same goes for the numbered sections of an entry.
- **Words that Turner lacks.** He has a Sanskrit word only where a later language has kept it. Where he has no entry
  for the very word that the book names, the link leads to that word in another dictionary: 1,806 articles to
  Macdonell's Sanskrit dictionary, such as *yūpa* 'sacrificial post', *upādāna* 'material cause' (Turner has only the
  verb, *dádāti* 'gives') and *gurukuḷa* 'the disciples of a guru' (*gurukula* 'teacher's house', not its two parts);
  16 Persian and Arabic loans to Steingass's, and 10 Kannada ones to Kittel's. `links.csv` names these words by their
  `Entry_Key`, and in Jambu they lead on to their own parts and to Turner. An inherited word whose Sanskrit form only
  Macdonell has, such as *maeṅka* 'the moon' (*mṛgāṅka*), is `formed` from it, because only an entry can have
  inherited words.
- **Loans.** A word is a loan from Sanskrit if it has sounds that Marathi would have changed (a single *k*, *t* or *p*
  between vowels, *kṣ*, *ṛ*, *ś* before *a*). Some 90 words like *deva* 'god', whose sounds are the same either way,
  have no mark. A learned word with a Sanskrit ending of its own (-*ka*, -*tā*, -*in*) that no dictionary has is
  `formed` and a loan; one with a Marathi ending (*vīrāvẽ* 'bravery') is `formed` and no loan.
- **Doubtful origins.** Where the origin that the book gives fits neither the sounds nor the meaning, or is in no
  entry, the word was read once more with the words around it and with Turner's text. 154 of 308 such words have a
  link now, for example *kaṭaka* 'army' and *bhāṅgāra* 'gold', whose Sanskrit words Turner lacks and Jambu has from
  the loans of Dravidian languages.
- **Loans without a link.** 26 learned words are in none of these dictionaries, such as *vaikharī* 'human speech' and
  *hṛṣīka* 'an organ of sense', and 28 loans come from Kannada, Telugu, Tamil, Arabic or Gujarati words that Jambu
  lacks. They have the loan mark only.
- **Kannada words that come from Marathi.** The book takes seven words from Kannada whose Kannada counterpart is itself
  a loan from Marathi in the other dictionaries, so that a link would lead in a circle. *ḍāṅgorā* 'proclamation',
  *ḍāṅgurā* and *ḍagara* belong to Jambu's own set j134 instead. *gaḍada* 'dark', *begaḍa* 'tinsel', *biraḍī* 'knot' and
  *huṇḍāraṇe* 'to butt' have only the loan mark, as doubtful.

## Repairs of DSAL's text

Three comparisons found slips of the digital text that reading had passed over:

- **The order of the alphabet.** A headword that stands in the wrong place is misprinted: between *romāvaḷī* and
  *rovaṇe* DSAL has a second *rokha*, 'a hell called raurava', which is *rorava*. Many misprints confuse two conjuncts
  (स्त्र for स्र, ध्द for द्ध).
- **The quotations.** Each one contains the headword. Where none does, the headword was compared with them.
- **The book's own references.** The lists "cf. …" name other spellings 10,740 times. 218 of these have no article of
  that spelling, and 164 of the 218 are one letter away from one.

DSAL writes a shortened second spelling ("उडाण, -न") wrongly as a word of its own and puts commas between the words of
a phrase. Both are repaired.

## Transcription

The transliteration follows the one that the book uses in its brackets (pp. xiv and xx), which DSAL has kept there:

| in the book | `Form` | |
|---|---|---|
| ए, ओ | e, o | DSAL's program has ē, ō |
| a nasal before a stop | ṅ, ñ, ṇ, n, m | *aṅga*, also after a long vowel: *kāṇṭāḷā* |
| a nasal at the end or before a vowel, and before *y r l v h s* in Marathi words | tilde | *aṅgavaṇẽ*, *kā̃sāra* |
| the same in Sanskrit words | ṃ | *aṃśa* |
| अइ, अउ | aï, aü | two syllables, unlike ऐ *ai*, औ *au* |
| every written *a* | a | also at the end: *dagaḍa* |

`conversion/tulpule-old-marathi.txt` writes this in Jambu's letters (kʰ, ŋ, r̩, ṁ).

## Seeded samples

Twelve samples of 40 articles each, drawn by `--sample SEED`, were read beside DSAL's text while the links were being
made. `sample-review.csv` has every article with its verdict. Spelling, grammar, meaning and idioms were right in all
480 (470 different articles). Of the links, 7 led to the wrong entry and 32 lacked something, such as the second part
of a compound or the loan mark:

| seed | 1999 | 2027 | 31 | 97 | 5 | 6 | 7 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wrong | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 1 |
| incomplete | 1 | 4 | 3 | 5 | 2 | 2 | 2 | 1 | 3 | 2 | 3 | 4 |

All of them are corrected, and after each sample the whole dictionary was searched for slips of the same kind. Most
slips were found in other ways: by reading beside each other all words with a rare sound change, all words that
Turner, Molesworth's dictionary or a neighbour in the alphabet put elsewhere, all compounds with fewer links than the
book names parts, and all open words that resemble a linked one. Last, the 1,765 words that still had no origin were
read one by one, and 181 of them got one.

Edge cases checked: the first and the last page, articles with several headwords, idioms, misreadings, abbreviations,
"See X" with homonyms, origins with two proposals, and words in two genders.

## Limits

- Nothing could be compared with the printed page. A misprint that gives another good word in the right place may be
  left.
- The links that are not the book's own are Claude's work, and no person has checked them.
- A word without a link is not one without an origin.
- `tests/test_tulpule_1999.py` checks the reader on made-up articles in the format of DSAL, and the rows against the
  tables. Running the importer needs the pages.

## Commands

```bash
P=data/other/forms/raw_data/tulpule_1999
uv run python $P/import_tulpule.py --pages pages.tar.xz               # dry run
uv run python $P/import_tulpule.py --pages pages.tar.xz --sample 7    # 40 articles beside their rows
uv run python $P/import_tulpule.py --pages pages.tar.xz --install
uv run python data/other/forms/raw_data/tulpule_citations.py --pages pages.tar.xz
uv run python -m pytest -q tests/test_tulpule_1999.py
```

The importer needs the real `data/form-identities.csv`, because the sidecars name the words by their permanent
addresses.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and release will bring up
to date.