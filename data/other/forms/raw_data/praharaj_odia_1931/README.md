# Praharaj, *Purnnachandra Ordia Bhashakosha* (1931–1940)

Gopal Chandra Praharaj, *Pūrṇṇachandra Oṛiā Bhāshākosha: A Lexicon of the Oriya Language*, seven volumes
(Cuttack: Utkal Sahitya Press, 1931–1940). Citation key `praharaj1931`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/praharaj/>, 9,272 pages saved on 31 December 2026 and used with
  permission via the SARVA project. The pages are not in this repository; `audit.jsonl.gz` names every entry,
  its headword and what became of it, without DSAL's text of the senses.
- **Print:** the scans at <https://archive.org/details/Purnachandra.Odia.Bhashakosha.Complete> (all volumes,
  Public Domain Mark). Their machine text knows only Latin letters, but it has the place of every word, so the
  printed line of 132,949 headwords could be found and read.
- **Included:** all 148,261 entries of the digital edition, with other spellings and forms that an entry lists.
- **Excluded:** the synonyms from Bengali, Hindi and other languages beside the headwords, the definitions and
  remarks in Odia, the quotations (`citations.csv.gz` has the works that they come from), and the front matter,
  which was read for the marks and abbreviations. 599 entries are defined in Odia only; their meanings are
  translated here, and a note says so.

## Files

| file | what it is |
|---|---|
| `import_source.py` | the command; `book.py` reads the whole dictionary, `outputs.py` writes the files |
| `extract.py`, `parse.py` | cut DSAL's pages into entries, and an entry into headwords, marks, brackets and senses |
| `odia.py`, `headwords.py` | the romanisation of Odia, and the headword line |
| `labels.py`, `origins.py`, `sanskrit.py` | the printed labels and places; what the brackets say about the origin; the spelling of the Sanskrit words in them |
| `words.py`, `english.py` | the words of an entry; the meaning made from its senses |
| `refs.py`, `meanings.py`, `likeness.py` | which entry "See X" means, the meaning taken from there, and whether two forms are one word |
| `formed.py` | words that the book explains as a form of another word, "the causative form of X" |
| `rows.py` | rows of the forms table |
| `signs.py`, `signs.txt` | the works that the quotations are taken from |
| `origins.csv.gz` | every origin that the book states: the word's mark, the language, the source word as romanised here and as printed, its meaning |
| `citations.csv.gz` | 16,810 pairs of a word and a work that it is quoted from, with the place |
| `audit.jsonl.gz`, `manifest.json` | what became of every entry; the checksum of the pages, the counts and the rounds of the review |
| `sample.csv`, `sample-review.csv` | the last twenty entries that were compared with the page; the verdicts on the last 41 |

```sh
python data/other/forms/raw_data/praharaj_odia_1931/import_source.py --pages pages.tar.xz --install
```

This needs the archive of the saved pages (`--pages` or `$PRAHARAJ_PAGES`), 6 GB of memory and about two
minutes, but neither the network nor the compiled tables.

### The tables

What was decided by reading or by comparison stands in these tables. `entry` is DSAL's page and the number of
the entry there, `p6:e7`; `word` counts the words of an entry from 1. The importer stops if a table names
something that it does not find.

| table | rows | what it holds |
|---|---:|---|
| `corrections.csv` | 6,587 | typing errors of DSAL and misprints of the book in one entry. `field` is `headword` (the Odia), `spoken` (the form that the romanisation shows) or `english`; `evidence` says what shows it |
| `english-slips.csv` | 5,693 | misspelled, divided and glued English words, for all entries |
| `latin-names.csv` | 980 | misspelled names of plants and animals |
| `name-slips.csv` | 483 | names of gods, persons, places and months that are misspelled in a few places (`Binshṇu`) or typed with a small letter (`śiba`) |
| `roots.csv` | 383 | Sanskrit roots whose sign for "no vowel" is lost (`anas` for `aṁs`) |
| `etymon-slips.csv` | 420 | source words that the rules read wrongly, because the note is a whole sentence ("from *tikta*", "*aṣṭan*, a numeral") or misprinted. An empty `meant` means that it names no word |
| `references.csv` | 293 | which entry "See X" or "feminine of X" means, where the rules choose the wrong one |
| `apart.csv` | 225 | senses that are a word of their own: `senses` of the `word` |
| `editorial.csv` | 657 | meanings written by hand, with the reason |
| `links.csv` | 16,709 | where a word comes from: see below |
| `page-breaks.csv` | 7,035 | how many entries at the head of a page of DSAL begin on the page before it in the print |
| `names.txt`, `sanskrit-b.txt` | 1,544; 522 | words that keep their capital letter; Sanskrit words that have *b* (Odia script writes *v* alike) |

## From entries to rows

DSAL gives an entry of its own to each spelling that the book prints in brackets: "ହରଗୋ(ଗୌ)ରା" stands there as
*haragorā* and as *haragaurā*. 12,290 entries repeat another one in this way.

| what the row is | rows | |
|---|---:|---|
| a word | 124,177 | the first or only word of an entry |
| a further word of the same entry | 6,284 | `:homonym:<n>`; the book itself numbers them as senses, but names another origin, class or place |
| an entry that only refers to another spelling | 12,247 | a variant of that word |
| a spelling that DSAL repeats the entry for | 10,898 | a variant |
| another word that DSAL repeats the entry for | 1,783 | `= <i>first word</i>` in `Notes` |
| a spelling or form that an entry lists | 9,004 | `:variant:<n>`, a variant |
| | **164,393** | |

`Entry_Key` is `praharaj1931:p<DSAL page>:e<number on the page>`, with `:homonym:` or `:variant:` behind it. A page of
DSAL is a printed page up to 7624. Then thirteen pages with letters follow (7625-ka to 7625-ḍa) and, after page 8004,
eleven more (8004-ka to 8004-ṭa); `Source` has the printed page number.

"X (See)" makes a word a variant of X only if it is another spelling or form of it. Otherwise it only takes the
meaning of X, and `Notes` has "see X". Of some 29,000 references about 3,000 lead to a spelling that several words share;
the number of the sense, the class, the mark and the source word in the brackets choose between them, and a root refers to a root.

## Columns

- **`Form`** is the word in the spelling of Turner's Odia words, made from the Odia script. Where the book's own
  romanisation shows another pronunciation, such as a final *a* that is not said, it decides.
- **`Gloss`** joins the senses with "; " and the words of one sense with ", ", without numbers, references and
  the names of sources. Words for the field of a sense stay in brackets: "(logic) a part of a syllogism".
  "The causative form of *Dābibā*" is no meaning: it stands in `Notes` as "caus. of", and where the book says nothing else
  the meaning is made from the other word, 'to cause to press down' (483 rows; for feminines and other forms the same way).
- **`Notes`** has the feminine, the noun, the causative and other forms that are no variants ("f.", or "f. of" where
  the row itself is the feminine), "see X", and the field or the kind of speech that no tag covers ("language of the law courts").
- **`Etymology`** has the origin that the book states, in romanisation: the source words, or the parts of a Sanskrit word.
- **`Tags`** has the word class and gender, the register, the places (below) and the loan tags.

## Marks, loans and places

Praharaj marks every word as Sanskrit (ସଂ, 62,913 words), native (ଦେ, 53,031), regional (ପ୍ରାଦେ, 10,160), foreign
(ବୈଦେ, 9,665) or rustic (ଗ୍ରା, 6,130). Sanskrit and foreign words have the tag `loanword` and the lender, where the
book names one. Rustic words are `colloquial`. In a native word, Hindi, Bengali or another neighbour is a lender only
where the book says "taken from"; elsewhere it compares.

16,810 quotations name one of 176 works. The dictionary quotes them for words of all kinds, the learned ones too.

Regional words have the dialects that the book names. 33 places are new in `cldf/dialects.csv` (`praharaj-ganjam`,
`-balasore`, `-jajpur` and so on), with coordinates from GeoNames (CC BY 4.0); Sambhalpur, Bastar and Cuttack were there.
*Garhjat*, the former hill states, has no point. 133 words that the book gives to Bhatri and 109 that it gives to Laria
(Chhattisgarhi) are words of these languages.

## Links

Praharaj names a source word for most native words, but very often a guess, and his Sanskrit words are not
Turner's headwords. So the links in `links.csv` were settled by comparison with Turner's CDIAL, whose Odia words
largely come from this dictionary. `how` says what decided:

| `how` | links | |
|---|---:|---|
| `turner` | 3,511 | Turner prints the same Odia word with this meaning; his entry and his "→" (borrowed) stand |
| `named` | 11,398 | the source word that the book names is a headword of Turner's or a word inside his entry, and sound and meaning fit |
| `sound` | 424 | another entry of his fits sound and meaning clearly better than the word that the book names |
| `read` | 1,376 | decided by reading |

`Link_Source`, the optional last column of the installed table, and `Source` in the sidecar say who stands behind a link:
Turner alone for `turner` (`CDIAL[7969]`), and for `sound` and `read` also Claude Opus 5.6, which settled them
(`CDIAL[491-4];claude-opus-5-6`), with the book between the two where it names the same source word. In the table, the links
`named` and the variants have none, because they are the book's own.

- **Sanskrit words** are borrowed from the Sanskrit word itself, not inherited. Of two or more headwords that are spelled
  alike, the one whose meaning fits the first sense was taken; all pairs whose meanings lie far apart were read. 77 words
  that the book marks as Sanskrit are inherited, because Turner lists the same form as an inherited Odia word.
- **Other words** are inherited, unless their sounds show a learned loan (*kṣ*, a single *k* between vowels …). Rustic words are
  mostly mispronounced Sanskrit and so count as borrowed unless their sounds say otherwise.
- **Derived words.** A feminine, causative or passive that the book calls a form of another headword is derived from it
  (1,017 rows).
- **Variants** have no link of their own.
- **Left open:** words for which the book names a source word that Turner lacks, or that does not fit, and compounds.
  `origins.csv.gz` has all the stated origins for later work.

5,901 rows are inherited and 7,622 borrowed through the forms table. 2,169 more are borrowed from words that Turner names
inside an entry, or from Hindi, Bengali and Panjabi words that he derives them from; these links need the etymology sidecar.
Links that were added later to words without one (19) stand at its end, each with its reason.

## DSAL's text against the print

- **Headwords.** Where the Odia and the romanised headword disagree (15,293 entries), both were compared with the scan, with the
  entry's own text and with Monier-Williams and Apte. 2,989 repairs follow from that.
- **English.** The whole English text was compared with the machine text of the scans, and every word that no other
  dictionary of Jambu has was read. Besides the misspelled words this showed 329 places where DSAL leaves out words or lines.
- **Brackets and numbers.** Some 60 notes on the origin lack their opening bracket and about 600 a closing one. In some 1,250 places
  the English has another number than the Odia sense; the Odia one stands.
- **Misprints of the book** are corrected only where the headword's place in the alphabet, the romanisation or a source word shows them.

## Reviews

Five random rounds, 101 entries together, were compared with the page images. Two entries had an error that matters: a reference read as a
meaning, and the sign for "example" read as the language name Urdu. Each was repaired together with all others of its kind.
The last round has none (`manifest.json`, `sample-review.csv`). Of 70 links drawn at random, none was wrong.
