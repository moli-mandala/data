# Molesworth, *A Dictionary, Maráṭhí and English* (1857)

J. T. Molesworth, assisted by George and Thomas Candy, *A Dictionary, Maráṭhí and English*. Second edition,
revised and enlarged by J. T. Molesworth (Bombay: printed for Government at the Bombay Education Society's
Press, 1857). Citation key `molesworth1857`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/molesworth/>, 920 pages saved on 31 December 2026 and used with
  permission via the SARVA project. The book is in the public domain. `audit.jsonl.gz` has the text of every
  article as DSAL gives it; the site's pages are not in this repository.
- **Print:** three scans at archive.org. `10522290bsb` and `india.history.resource.18455` show the printing of
  1857. `molesworthsmarat0000ngka`, whose images were used for reading, is the facsimile of 1975 (Pune:
  Shubhada-Saraswat Publications, second impression 1982), in which most of the book's errata are corrected.
  It has lost some dots and small signs, and some specks in it look like dots. So all corrected headwords were
  read a second time in large pictures, and the doubtful ones in `10522290bsb`.
- **Included:** the whole dictionary, pages 1–914, and its Addenda, pages 915–920. A page of DSAL is a printed
  page, but an article that begins at the foot of one is often filed on the next. What the Addenda add to a
  word of the main part ("Add:—") is in the article of that word, where DSAL has put it.
- **Excluded:** the preface and the page of errata. The preface was read for the marks and the sounds. DSAL had
  entered all but 13 of the 86 errata, and these are in `corrections.csv` and `spelling.csv`.

## Files

| file | what it is |
|---|---|
| `extract.py`, `manifest.json` | cuts the saved pages into articles; the checksums of the pages |
| `parse.py` | splits an article into headwords, grammar, marks, origin and senses |
| `origin.py`, `meaning.py` | read the bracket on the origin; make the short meaning and find references |
| `romanise.py` | writes Devanagari in Turner's transcription of Marathi |
| `link.py` | finds a word in CDIAL |
| `import_molesworth.py` | the command: rows, texts, links and audit |
| `audit.jsonl.gz` | every article: DSAL's text, its rows, and how each link was found |
| `sample.py`, `sample-review.csv` | draw a sample; the 120 articles that were compared with the page |

```sh
make ingest SOURCE=20261231-molesworth-marathi
```

This needs neither the network nor the saved pages, but the real `cldf/forms.csv` and `cldf/edges.csv` (Git
LFS), where it looks up CDIAL's Marathi words. With the folder of the saved pages as an argument the importer
starts from those.

### The tables

What was decided by reading stands in these tables. `Page` and `Entry` are DSAL's page and the number of the
article there; `26+1` is the first word inside article 26. `Head` is the number of a headword in its article.
The importer stops if a table names a word or a text that it does not find.

| table | rows | what it holds |
|---|---:|---|
| `letters.csv` | 106 | letters that DSAL mistypes alike in many words: `Typed` (a regular expression) → `Printed` |
| `spelling.csv` | 488 | single headwords that DSAL mistypes, or whose sign is broken or wrong in the book |
| `corrections.csv` | 856 | single places of the text. `Field` is `text` (the first `Old` becomes `New`), `heads` (the list of headwords), `end` (the end of the article, typed into entry `New` of the page) or `join` (the entry is a line of the article before it) |
| `heads.csv` | 281 | the headwords of an article, `\|` between them, where the rules read the list wrongly; one with a grammar of its own has it in brackets: `कोल्हांटीण [noun f]` |
| `inner.csv` | 958 | words explained inside the article of another word: where they begin (`Printed`), where the article goes on (`End`), and `Reading` `S` if the word is Sanskrit like its article though it begins otherwise |
| `glosses.csv` | 1,152 | short meanings written by hand, for the article or for one `Head`. An empty `Gloss` means that the article has none of its own and takes the one of its reference |
| `references.csv` | 820 | the article that "See X" means. `116.49` makes the word a variant of that article's headword (`#2`: of its second one), `~116.49` only gives it the meaning; `~` alone: the rules find the article, but it is another word; `-`: none |
| `links.csv` | 1,762 | words found in CDIAL by reading: `9135` inherited from this entry, `>9135` borrowed from it, two numbers for a word that Turner has twice, `f_…` for the word of another modern language that Turner derives it from, `-` for another word than CDIAL's |
| `bases.csv` | 1,228 | which of several articles is meant where a bracket names the words that a word is made from; `-`: no part of the word, `?`: it has no article |
| `joints.csv` | 2,217 | compounds whose parts no article names, `फुकट\|खोर` |
| `sounds.csv` | 74 | how च, ज or झ is said in a word for which the book prints an exception |

## From articles to rows

DSAL lists 63,788 entries. One of them is a line of the article before it.

| `Entry_Key` | rows | what it is |
|---|---:|---|
| `molesworth1857:p<page>:e<number>` | 63,787 | the first headword of an article |
| `…:head:<n>` | 18,494 | its other headwords |
| `…:word:<n>` | 958 | a word explained inside the article |
| `…:word:<n>:head:<n>` | 110 | the other headwords of such a word |
| | **83,349** | |

- **Headwords.** An article can have several: other spellings, a popular or poetic form, words of one family,
  or phrases. DSAL lists them word by word, so that a phrase looks like a list. `॰` for the word before, endings
  after "or" and hyphenated endings are written out.
- **Words inside articles** have a row if the book gives them a grammar of their own. In `inner.csv` a `form` is
  the word itself with another spelling or ending, a `word` is another word, and `apart` is an article that DSAL
  ran into the one before it.
- **Variants.** A headword is a variant (`Variant_Of_Key`) if it is another spelling, a corruption or a popular
  form of the same word: within an article, or because the article says so ("Commonly X", "See X"). "See X" can
  also name a synonym; then the row has only the meaning of X. Where an article has several headwords and names
  several others ("मेजमान, मेजमानी See मेजबान & मेजबानी"), each headword takes the one that it resembles most. If
  several articles have the headword X and none fits better, the meaning is "see X" or "same as X".
- **Short meanings** (`Gloss`, about 80 characters at most) are the leading clauses of the senses in Molesworth's words,
  without brackets, examples and remarks on use. A meaning of one or two words keeps what limits it: पाईत is
  "foot (of a bed, hill, field etc.)". The thing stands before the tone of the word: "A light or slighting term
  for the neck" is "neck (light or slighting term)". A noun has no sense "To …": that one belongs to a phrase,
  which stays in the full article. 1,020 meanings were written by hand, most of them because the article speaks
  about the word before it defines it ("Weaver's term"), or because the rule would cut a phrase in the middle.
- **Full articles** are `definition` texts of the first headword (43,884), unless they say no more than the short
  meaning. `[sign]` stands for a printed sign that DSAL could not type.

## Columns

- `Native` is the printed Devanagari, corrected. `Form` is derived from it; the book has no romanisation.
- `Etymology` has the bracket on the origin with its codes written out: "नख्खास (Arabic)", "Diminutive of चिरटा".
- `Notes` has "uncommon" for Molesworth's *unc.*
- `Tags`: the grammar; `poetic`, `colloquial` (Vulgar), `vulgar` (Low, Obscene), `archaic`; `reduplicated`,
  `diminutive`, `intensive`, `caus`; `onomatopoeia` where the book says "Imit." or that the word imitates a
  sound; `prefix` and `suffix` where the meaning says so.

## Sounds

The profile is `cdial`, as for CDIAL's Marathi words.

- **Short *a*** is written where it is said: करणें is *karṇẽ*. The rule needs the joint of a compound (फुकटखोर is
  *phukaṭ-khor*). It is known where an article names both parts, from `joints.csv`, and where a vowel letter stands
  inside the word (आदळआपट *ādaḷāpaṭ*). Doubled words are read in halves (खरोखरीं *kharokharī̃*).
- **च and ज** are *ʦ* and *ʣ* before *a, ā, u, ū, ai, o, au*, and *c* and *j* before *i, ī, e* and in *cy*, *jy*.
  In words marked S, (S), P, A or H च is always *c*, and in Sanskrit words ज is always *j*. झ follows ज. This is
  Molesworth's own rule (under च and ज); he names the exceptions word by word.
- **Sanskrit words** keep every short *a* but the last (गणपति *gaṇapati*), and their anusvara is a consonant.

5,408 rows hang on a CDIAL entry under which Turner writes the same word. He and the rule agree on the short *a*
in 5,392 of them.

## Regions

C, R, W and N. D. name the region in which a word "is especially used" (preface, p. xvi): the dialects
`molesworth-konkan` (1,706 rows), `molesworth-rajapur` (978, Rajapur and the country south of it),
`molesworth-wari` (249, the country around Sawantwadi) and `molesworth-north-desh` (19). P before the meaning is
"provincial" and gives the tag `dialectal` (693). A word without a letter is not marked for a region.

## Loanwords

- **S and (S).** (S) is "a Sanskrit word, but of well-established use amongst the educated speakers of Marathi";
  a bare S "is still Sanskrit, and is used in Marathi only by the learned". Both give `loanword loan:Sanskrit`,
  the bare S also `formal`. `S C` is the southern Konkan.
- **P, A, T, Port.** after the source word are Persian, Arabic, Turkish and Portuguese. The preface says that the
  Persian and Arabic words came through Hindustani and are quoted in its form.
- **H** (Hindustani) gives no loan tag: it "may be understood as simply intimating that the words are current in
  both these languages".
- A mark on a word that CDIAL has as inherited gives no tag either. It stays in `Etymology`. A word that CDIAL has
  as a loan is tagged `loanword`, whether it has a mark here or not.

## Links to CDIAL

Molesworth names many Sanskrit words, but a word is not linked for that alone: his "from Sanskrit X" agrees with
Turner in only about two words of three. About 7,300 of CDIAL's 7,850 Marathi words are in this dictionary in the
same spelling, nasal vowels aside, so Turner's own placing of the word decides.

| | words |
|---|---:|
| inherited: CDIAL has the same Marathi word with the same meaning | 4,948 |
| inherited: the same, found by reading | 912 |
| borrowed: marked S or (S), and CDIAL has the word as a headword with the same meaning | 2,680 |
| borrowed: the same, or a loan that Turner names, found by reading | 691 |
| borrowed: Turner has the word as a loan, or as inherited without a remark, though it is marked S | 27 |

- **Read by hand** were the words that CDIAL has in the same spelling but with other English words, under several
  entries or with a nasal vowel more or less, and 717 learned words whose meaning did not match by program. 565 of
  the 717 are the CDIAL headword and 152 are not.
- **A word is a loan if either book calls it one.** Turner's arrow "←" is followed as in the rest of Jambu, and a
  bare S makes a word a loan that Turner lists without a remark. (S) alone only names the origin, so Turner's
  placing stands, unless the word keeps a consonant that inheritance would have changed (चरित).
- **Learned and popular form.** In "अंजलि … S pop. अंजळी" the learned form is the loan and the popular one the
  inherited word.
- **The sidecar** (`data/other/forms/etymologies/20261231-molesworth-marathi.csv`, 320 links of 189 words) holds
  what the forms table cannot: 127 words that Turner has under two or three entries, loans from a word of
  another modern language (49), and extended stems. Rows that are added there later for other words stay when the
  importer runs again, if they have a note. For a word that the importer links itself, a later row stays if its note
  begins with "Turner has the same word": Turner lists that word in another entry, or in a second one. 12,818 learned
  Sanskrit words got a link there on 2 January 2027 ([review](../../../../../source_checklists/20270102-learned-words-review.md)).

## Links between Marathi words

10,907 words name the Marathi word or words that they are made from (`Derivation_Parent_Keys`): 8,209 one,
2,698 several. They come from the bracket ("(टाळ & कुटणें)"), or from the article in which the word stands. A word
is linked only if every word it is made from has an article. If a word has several articles, the meaning that the
bracket gives it, its label or `bases.csv` picks one.

## DSAL's text against the print

- **Headwords.** Every headword was compared by program with a machine reading of its page image, and where they
  differed the image was read. Headwords were corrected in 683 of the 63,788 entries. Typical slips are ष्ट for वृ,
  स्त्र for स्र, ञ for त्र, a missing virama, and wrong words where the book prints only an ending after "or".
- **Broken letters.** About 120 of these headwords have a broken or wrong sign in the book itself. The alphabetical
  order, the ending of the verb or the sense shows them (माहेर *māher* 'mother's house', printed माहर). CDIAL has
  two of the misprints as words (10021 *māhar*, 5346 *j̈harakṇẽ*).
- **English text.** It was compared with the machine readings of the three scans and one more made here. That
  showed about 580 slips, a third of them on pages 358 to 360, and one passage that DSAL skipped (801:41). The
  book's own odd spellings are kept.
- **Ends of articles.** The book prints the last words of many articles at the end of the line above or below.
  DSAL typed 37 of them into the wrong article.

## Reviews

Claude read the articles, compared them with the page images, chose the links and made the reviews below.

- Six random samples of 20 articles were compared with the page images. Four of the 120 had an error, which was
  corrected together with others of its kind; the last two samples had none (`sample-review.csv`).
- Whole classes of rows were read through: references that several articles could answer, second spellings, words
  inside articles, words whose first clause is a remark, derived words that do not look like their base, and
  words with several possible bases.
- `tests/test_molesworth_1857.py` checks that the importer still gives the installed rows and that no
  relation points nowhere or in a circle.
