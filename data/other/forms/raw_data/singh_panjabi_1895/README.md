# Singh, *The Panjabi Dictionary* (1895)

Bhai Maya Singh, *The Panjabi Dictionary* (Lahore: Munshi Gulab Singh & Sons, 1895; 1,221 pp.).
Citation key `singh`.

The book revises the dictionary that the mission at Ludhiana printed in 1854. It gives every word in
roman and in Gurmukhi letters and marks words of Multan, Pothohar and Kangra. Turner took most of his
Panjabi words from it: 5,744 of the 7,215 in CDIAL stand here in the same form and under the same CDIAL
entry.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/singh/>, 1,221 pages copied on 31 December 2026 and used
  with permission via the SARVA project. `source.jsonl.xz` holds the text of the entries, and everything
  else is made from it. The saved pages are not redistributed: `pages.tar.xz`, SHA-256
  `471142e9f3dc835addbe8038b77c0bb924e8d7ec0cac63ba1776cb6d526a3587`.
- **Print:** corrections were read from a scan of the offset reprint of 1961,
  <https://archive.org/details/dli.ernet.240991>. Printed page *n* is image *n* + 8 up to page 852 and
  *n* + 10 from page 853.
- **Included:** the whole dictionary, 28,874 entries. DSAL counts 28,873 headwords. One of them is a note
  on the letter ਵ (p. 1180), and two entries are run into the one before them at a page break (pp. 16
  and 861).
- **Excluded:** the preface and the note on ਵ.
- Page 23 has no text of its own at DSAL and nothing is missing there: it lies in the middle of the long
  entry AKKH 'eye', which DSAL has whole on page 24.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: builds the source files, the audit and the manifest |
| `extract.py` | reads the entries and applies the corrections; also makes `source.jsonl.xz` from the pages |
| `headwords.py` | compares the roman headword with the Gurmukhi |
| `parse.py`, `words.py` | cut an entry into senses, labels, compounds and phrases, and into words |
| `lexicon.py`, `relate.py`, `compounds.py` | cross-references, spellings of one word, compounds written out |
| `links.py`, `match.py` | look for each word in CDIAL; `match.py` is that of `turner_nepali_1931`, as corrected in pull request 50 |
| `rows.py` | rows, longer texts, sidecar and audit |
| `text-corrections.csv`, `headword-corrections.csv`, `spelling.csv`, `latin.csv` | by hand: corrections, see below |
| `reference-readings.csv`, `homographs.csv`, `spelling-pairs.csv`, `phrase-words.csv`, `compound-readings.csv`, `later-senses.csv` | by hand: 897 decisions on single entries, each with its reason |
| `link-decisions.csv` | by hand: 1,879 links accepted or refused, each with its reason |
| `links.csv` | the link of every word that CDIAL has something for, its basis and the candidates left out |
| `audit.csv.xz` | every headword, compound, phrase and proverb, and what became of it |
| `sample-review.csv`, `manifest.json` | the entries compared with the printed page; counts and checksums |

## Entries → audit → rows

| line of the audit | lines | what became of it |
|---|---:|---|
| headword | 30,067 | 29,982 rows; 85 only repeat the entry before them |
| compound with a word class of its own | 6,102 | a row each |
| phrase with a verb | 4,315 | in the `usage` text of the headword |
| proverb or example | 1,304 | in the `usage` text of the headword |
| further or later sense | 108 | joined to the compound, phrase or headword that it belongs to |
| | **41,896** | **36,084 rows** |

There are more headword lines than entries, because one entry can hold several words. A sense marked
(M.), (Poṭ.) or (K.) is a word of another language, and a sense with an origin of its own is another word
(`homographs.csv` has the cases that the book does not mark). Entries that a brace joins share one
explanation.

## Modelling

- **Languages.** `P`, and for the labels (M.) Saraiki with the dialect Multan (2,640 rows), (Poṭ.)
  Pothohari (462) and (K.) Kangri (501). The book nowhere explains its labels. The preface thanks O'Brien
  for his glossary of the Multani dialect, and Turner quotes the (K.) words as Kangri.
- **`Entry_Key`** is `singh:p<page>:e<number on the page>`, then `:2` for a second word of the same
  spelling, `:srk`, `:poth` or `:kgr` for a word of another language, and `:c<n>` for a compound, with
  `:c<n>:2` for its other forms. `Source` gives the page, `singh[p. 24]`.
- **`Form`** is the printed roman spelling, corrected and in lower case. A raised dot marks ਹ where it is
  a letter and no breath (`sab·há`, ਸਬਹਾ).
- **`Native`** is the Gurmukhi, corrected and in standard order. Compounds have none in the book.
- **`Gloss`** holds the meanings. Labels, cross-references, origins, participles and remarks are taken
  out. An entry that only says "see X" has the meaning of X. 116 words have no meaning in the book, and 13
  variants of them have none either.
- **`Etymology`** holds the book's statement of origin in its own words (2,835 rows).
- **`Notes`** holds "same as", "see", "used with", plurals and participles, and "also said with v" for
  the book's (V.).
- **`Tags`** come from the printed word class and origin label. `loanword` and `loan:<Language>` stand on
  2,201 rows (Arabic 907, Persian 648, Sanskrit 351, Hindi 209, English 64).
- **Compounds** with the class of a noun, adjective or adverb are rows formed from the headword
  (`Derivation_Parent_Keys`). Forms that the book shortens are written out: `akál maut or mirt` gives
  `akál maut` and `akál mirt`.
- **Spellings** that the book joins ("i. q.", "see", a brace) are variants of one main row if they are
  one word: 29,982 headword rows make 22,830 words. "See" is not enough when the meanings or the forms
  differ (a verb and its causative, a noun and its diminutive).
- **Entry texts:** `usage` (3,014) for phrases, proverbs and examples, `source-note` (1,224) for what the
  book tells about a plant, a custom or a medicine.

## Links

`links.csv` names the basis of every link. The first of these that applies decides:

| basis | words |
|---|---:|
| decided by reading: CDIAL prints the word and gives its meaning in other words | 785 |
| decided by reading: the book derives the word from this Sanskrit word | 332 |
| decided by reading: Turner marks the word as a loan, or perhaps a loan | 148 |
| decided by reading: other reasons | 38 |
| CDIAL prints the same Panjabi (Lahnda, Multani, Pothohari, Kangri) word with a like meaning | 5,410 |
| the same, for a spelling that differs in length, nasal vowel, ṇ and n, or b and v | 784 |
| the same, where several CDIAL entries fit: by the first meaning | 101 |
| **linked** | **7,598** |
| decided by reading: CDIAL's words of this spelling are other words | 575 |

Of these, 7,109 are reflexes and 489 loans. A word that keeps the sounds of the Sanskrit word from which
the book derives it is a loan. "Corrupted from the Persian word …" is often a guess that Turner does not
share; his placing then stays, and the book's words stay in `Etymology`. Turner names many loans only
behind an arrow ("H. hāthī m. (→ P. hāthī m.)"). About 50 of those that stand in this book were
missing from the compiled tables; they were taken from his text.

Only one row of a family of spellings carries the link, unless CDIAL has two spellings under different
entries.

| link of the row | rows |
|---|---:|
| under a CDIAL entry (`Parameter_ID`) | 5,806 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 238 |
| in the etymology sidecar | 331 |
| variant of another row (`Variant_Of_Key`) | 7,797 |
| formed from another row (`Derivation_Parent_Keys`) | 5,575 |
| none from the importer | 16,337 |

The sidecar `data/other/forms/etymologies/20261231-singh-panjabi.csv` begins with 516 links that the source
file cannot express: a word that CDIAL lists under several entries, a loan from a word of a modern
language, and a loan from a numbered section of an entry. Its IDs follow from the order of the rows, so run
the importer again after any change to the rows.

### Words that CDIAL does not print

The importer links a word only if CDIAL prints it as a Panjabi, Lahnda or Kangri word. The others were
compared with all entries of CDIAL and with each other afterwards. That gave 5,266 of them an origin: 5,369
links, which stand after the importer's own in the sidecar, each with its reason in `Notes`. The importer
keeps them when it runs again.

| kind | links | |
|---|---:|---|
| `derived` | 2,578 | formed from another word of this book (2,015) or from a word of CDIAL (563) |
| `reflex` | 1,762 | inherited |
| `borrowed` | 826 | a loan, mostly from Sanskrit; 62 from Hindi |
| `component` | 203 | the parts of 101 compounds and phrases |

- **How they were found.** A matcher that had learned from the linked words of the neighbouring languages
  proposed an entry by form and meaning. Words with the stem of a linked word of this book were found by
  their endings: `gʰarāṭaṇ` 'the wife of a miller' from `gʰarāṭ`, `ḍʰulvāī` 'carrying (a burden)' from
  `ḍʰulāuṇā`. All proposals were read, and compared with Turner's article and with the same word in
  Platts, Sen and Turner's Nepali dictionary.
- **Loans.** A word is a loan if it keeps a sound that inherited words have lost or changed: `bibek`
  'discrimination' keeps the k of `vivēka`, while `neṛ` 'nearness' has lost that of `nikaṭam`. Where no
  sound decides, it goes with the same word in the other dictionaries.
- **Loans from Hindi.** Panjabi has a short vowel and a double consonant in `haḍḍ` 'bone', a voiced stop
  after the nasal in `kaṇḍā` 'thorn', and ṇ for a single n between vowels. So `hāṛ` 'bone' and `kā̃ṭā`
  'thorn' are Hindi, and their notes name the Panjabi word. Forms that Turner himself prints as Panjabi
  stay with him.
- **Unsure.** 62 links have the status `uncertain`.
- **Left open.** 11,095 rows have no origin yet. 1,179 of them are marked as loans from languages that
  CDIAL does not cover (Arabic 675, Persian 440, English 58, others 6). The rest are names of plants,
  animals and places, words that Turner does not have in any language, and learned Sanskrit words without
  an entry of their own. For 229 of them the book names Sanskrit or Hindi in `Etymology`. They have no
  loan mark, because it does not say whether a word was inherited or borrowed.

## Corrections

**Headwords.** The book spells every headword twice, so each spelling checks the other. 27,251 agree
letter by letter. The other 1,621 were read on the page image: DSAL or the printer has the roman wrong in
603, the Gurmukhi in 561 and both in 21, and 436 differ in print and are kept. Eight more were corrected
where the comparison shows nothing, such as a vowel lost in the roman (`ḌHṬṬHÁ`).

**Entries** (`text-corrections.csv`, 1,421):

| reason | corrections | example |
|---|---:|---|
| misprint | 582 | "To gape to yawn" for "To gape, to yawn" |
| misread by DSAL | 307 | `Aṉḍiḷṭh` for `Aṉḍiṭṭh` |
| a dash, bracket, stop or label missing or in the wrong place | 301 | |
| wrong or misprinted word class | 127 | *a.* for *v. a.* |
| parts printed in the wrong order | 22 | |
| hyphen of a line end | 19 | |
| two words of the same spelling under one word class | 11 | ḌÁLÍ "a branch …; a basket of fruit" |
| other | 52 | |

`spelling.csv` corrects 593 misspelled English words and `latin.csv` 317 names of plants and animals
("Acacia Fanesiana"). `reference-readings.csv` has 199 cross-references that name the wrong word or lead
to another one: "gaj pípal, see Gaj" means the plant GAJPÍPAL, not the elephant.

The errors were found in four ways: by the two spellings of the headwords, by aligning all 1,221 pages
with the machine-read text of the scan, by reading lists of rare words, letters and labels, and by
following every cross-reference and comparing the meanings at both ends. The page image decided.

## Transcription

`conversion/singh.txt`. The book's `ṉ` is ṇ, and its `ṇ` is n, or a nasal vowel at the end of a syllable;
`á í ú` are long, `chh` is cʰ and `w` is v. Every installed form is covered. A doubled consonant after a
nasal is written once.

## Compared with the printed page

`sample-review.csv` lists 458 entries that were read against the page image: 400 drawn at random in 20
rounds of 20, 36 of the entries with the most compounds, and 22 difficult cases (first and last page,
page breaks, entries under a brace, rare letters). 15 had a material error. Each kind was corrected in
the whole book before the next round, and **the last round has 0 of 20**.

## Limits

- The text was not proofread letter by letter. Misprints in Panjabi words that look like other Panjabi
  words can remain.
- The definition of BAṆḌAR (p. 90) breaks off in the print after its first word.
- Many "i. q." and "see" notes name a word that is only similar. Where the meanings show it, the words
  are kept apart.

## Commands

```bash
uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py              # count only
uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py --install    # write the files
uv run python data/other/forms/raw_data/singh_panjabi_1895/import_source.py --sample 7   # entries to compare
uv run python data/other/forms/raw_data/singh_panjabi_1895/links.py                      # links.csv anew
uv run python -m pytest -q tests/test_singh_panjabi_1895.py
```

The importer works offline and needs no compiled table. Only `links.py` reads `cldf/forms.csv` and
`cldf/edges.csv`, and it needs the real files, not Git LFS pointers.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build will bring
up to date.
