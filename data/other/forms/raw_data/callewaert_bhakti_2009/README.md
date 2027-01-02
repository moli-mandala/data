# Callewaert, *Dictionary of Bhakti* (2009)

Winand M. Callewaert, with the assistance of Swapna Sharma, *Dictionary of Bhakti: North-Indian Bhakti
Texts into Khaṛī Bolī Hindī and English*, 3 volumes (New Delhi: D.K. Printworld, 2009; ISBN
978-81-246-0529-5 for the set). Citation key `callewaert2009`.

It is a dictionary of the words of the bhakti poets, from the songs of Nāmdev, Kabīr and the Ādi Granth to
Sūrdās and Tulsīdās. Each entry gives a headword as the texts spell it, its modern Hindi equivalent, often
its Sanskrit, Persian or Arabic source, an English definition, and quotations with their place in the
edited text. Spelling variants and inflected forms follow under the headword.

## Source and rights

- **File:** `Dictionary_of_Bhakti_Full.pdf`, 32,179,342 bytes, 2,205 pages, from
  <https://archive.org/details/20231001_20231001_1754>. SHA-256
  `8010c6fcc59906cd22f7baf616eb131c449f078229a9eb13c9127565533034a2`; the SHA-1 is the one archive.org lists.
- **Licence:** none given. The book is © the author and says "All rights reserved"; it allows brief
  quotations and nothing more without written permission. The author posted it in parts on
  [Academia](https://kuleuven.academia.edu/WinandCallewaert), and the archive.org file joins them. The PDF is
  not in this repository, and neither are the verses that the dictionary quotes or its longer commentary.
  What is here: headwords, short definitions, the brackets that name an equivalent or a source, and the
  address of each citation.
- **Included:** the whole dictionary, PDF pages 17–2205 (1325 is blank). **Left out:** pages 1–16, scanned
  front matter with the lists of texts and abbreviations.

**Page numbers are those of the PDF**, not of the printed book. The numbers at the top of this file's pages
skip where the author's chapter files meet and end at 2206; the book's end at 2187. So a citation reads
`callewaert2009[PDF p. 39, col. 1]`, the page on which the entry begins. Number at the top of the page minus
PDF page: −16 on PDF 17–670, −11 on 671–1037, −10 on 1038–1326, +1 on 1327–2205.

## Extraction

No OCR. The PDF is typeset, but its Hindi is in the font Pavitri, which stores Latin characters: the text
layer reads `v¡dojh` for अँकवरी.

- `pavitri.py` turns those characters into Devanagari. The map was drawn from the outlines in the 14
  embedded font subsets, which all use one character for one glyph, and about 80 words with doubtful or rare
  glyphs were compared with the page images.
- `layout.py` reads the glyphs with pdfminer and cuts the two columns into entries. A headword is bold
  Pavitri at 16 pt, a sub-headword bold at 14 pt. Bold is a text rendering mode here, not a font, so
  ordinary text extraction loses it.
- `parse.py` splits an entry into headword, sub-headwords, numbered senses, brackets, counts and citations,
  and mends unbalanced brackets. `gloss.py` keeps the definition and drops quotations and commentary.
- `extract.py` writes the result to `records.jsonl.gz`, one record per printed entry. Everything after that
  runs without the PDF. `sha256` in a record is the hash of the whole printed entry.

## From entries to rows

| printed | count | outcome |
|---|---:|---|
| headwords | 28,747 in 28,595 entries | installed |
| sub-headwords of one word (variants, inflected forms, compounds, derivatives) | 27,844 | installed |
| idioms and phrases of several words | 3,394 | `audit.csv.gz` only |
| pieces of words such as `-की` | 17 | `audit.csv.gz` only |

A form gets one row per language in whose texts the dictionary quotes it, which makes 63,055 rows, and 937
more rows hold the Persian and Arabic words that it names as sources: 63,992 in all. `audit.csv.gz` has a
line for each of the 60,002 printed units, with its citations, bracket, outcome, keys and notes.

**Languages.** The dictionary does not label the language of a word, only the texts it is quoted from, so
the text decides:

| texts | language | rows |
|---|---|---:|
| *Rāmacaritamānasa* (T), *Padmāvata* (P) | `OAw` Old Awadhi | 17,056 |
| Sūradāsa (Su), Nandadāsa (N), Gadādhar Bhaṭṭ (G, Gc), Hit Harivaṃśa (H), Haridāsa (HA, HK), Kevalarāma (Ke), Harirāma Vyāsa (V) | `Brj` Braj | 13,306 |
| songs 111, 114, 118 and 122 of Kevalarāma | `OP` Old Punjabi | 114 |
| all others: Kabīr, Dādū, Nāmdev, Raidās, Gorakhnāth, Haradāsa, Sundaradāsa, the Ādi Granth, the Sarvāṅgī, the Parcaīs; also words with a count but no citation | `OH` Old Hindi | 32,579 |
| sources of loanwords | `Pers` 551, `Ar` 386 | 937 |

The last group is mixed in language, and `OH` there means only "early Hindi in the wide sense". `GD`, cited 22
times, is missing from the book's list of texts and also goes under `OH`.

**Definitions.** "No meaning given" means "the meaning of the previous entry" (front matter), so a form
printed without a definition takes that of the form before it, a compound only from another compound, and one
that says "see X" from X. A definition that fits a single quotation is marked "(contextually)", the book's
"cont.", and is not handed on, nor is a remark like "to come (of death)". Where the book numbers senses, the
numbers stay. 159 rows have no definition, because the book gives none that applies.

**Links between rows.** All are the dictionary's own. Variants, compounds and derivatives are joined within
one language only.

- The first form of a word is its head; its spellings and inflected forms point to it with `Variant_Of_Key`
  (20,966 rows). 1,458 words are joined in the same way to another entry, because the book says "see X". It
  also says "see" for synonyms: 363 such references are to a different word and are only noted in the audit.
- Compounds and derivatives printed under a word have it as `Derivation_Parent_Keys` (4,154).
- `[P. ḫudā]` makes the word a `loanword` with `Borrowed_From_Key` to a `Pers` or `Ar` row (1,458). Where the
  book traces a Persian word to Arabic, the link goes to the Persian one. The book seldom translates these
  words, so 777 of the 937 have no definition. Sanskrit words in brackets are not donors: they stay in the
  text.
- `Etymology` holds the bracket, with its abbreviations written out.
- The dictionary cites Turner's *Comparative Dictionary* by number once (kandha, 2720), and that is the only
  link that the importer makes to it. 28,296 more words were linked afterwards, in the etymology sidecar; see
  the [review](../../../../../source_checklists/20261231-origins-review.md).

**Keys** are positions: `callewaert2009:p0039:c1:e04` is the fourth entry that begins in column 1 of PDF page
39; `:s02` its second sub-headword, `:l2` the second word of an entry that lists several homonyms under one
heading ("1-3"), `:a2` the second of two alternative spellings, and the ending is the language.

## Transcription

`Native` is the Devanagari as printed. `Form` is its romanisation (`roman.py`), with every inherent *a*
written, also at the end of a word, because it counts in the metre: भगत `bhagata`. `ï` and `ü` are vowels
after *a* that do not form *ai*, *au* (गइ `gaï`). The profiles `callewaert-bhakti` and
`callewaert-bhakti-donors` turn both kinds of row into the house letters (`kh` → `kʰ`, `ṅ` → `ŋ`, `r̥` → `r̩`,
`ṃ` → `ṁ`; for Persian and Arabic `ḫ` → `x`, `ġ` → `ɣ`, `ǧ` → `j`).

Two letters have a second value in these texts, and the Hindi equivalent in the bracket shows which:

- `ष` is often written for *kh* (देषै `dekhai`, [देखना]), otherwise it is *ṣ*;
- `ङ` stands for the flap *ṛ* or *ṛh* unless a consonant or a nasal sign shows that it is *ṅ* (गाङना `gāṛanā`).

The audit's `Reading_Basis` says how each was settled. In 55 forms nothing decides, and the usual value is
used.

## Decisions by hand

Each table gives the entry and the reason, and the importer stops if a line no longer applies to anything.

| table | lines | for |
|---|---:|---|
| `corrections.tsv` | 103 | misprints that break an entry's structure |
| `readings.tsv` | 44 | `ष` and `ङ` that the brackets do not settle |
| `definitions.tsv` | 102 | definitions that stand in a bracket or a remark, or that a form must not inherit |
| `references.tsv` | 181 | what "see X" refers to, and whether X is the same word |
| `relations.tsv` | 194 | whether a sub-headword is a variant, a compound, a derivative or a word of its own |
| `donors.tsv` | 43 | foreign words in a bracket that are not the source of the headword |

## Checks

- The 42 chapter headings are found in order, no glyph is left undecoded, and headwords that stand out of
  alphabetical order were looked at.
- All definitions were compared with the printed text for early stops. About 1,500 links between words and
  966 words named as a source were read through.
- `sample.csv` holds 20 random rows that were compared with the page images: no error
  (`sample-review.tsv`). Two earlier samples of 20 had one error each, a verb labelled intransitive and a
  definition that fitted one verse only. Both kinds were corrected throughout before the next sample was
  drawn.
- `tests/test_callewaert_bhakti.py` rebuilds the rows from the records and compares them with the installed file.

## Rebuild

```sh
make ingest SOURCE=20261231-callewaert-bhakti
# or, starting from the PDF (about a minute):
uv run python data/other/forms/raw_data/callewaert_bhakti_2009/import_source.py --install --pdf Dictionary_of_Bhakti_Full.pdf
```

## Open questions

- About 10,300 words still have no link. 2,107 learned Sanskrit words that Turner lacks, such as *nāyaka* and *muni*,
  lead to Macdonell's dictionary since 2 January 2027 ([review](../../../../../source_checklists/20270102-learned-words-review.md)).
- The 3,394 idioms have definitions in the records and could be installed if the database gets a place for
  phrases.
- Words quoted from the mixed-language texts could be divided further, for instance by giving the Ādi Granth
  its own label.
