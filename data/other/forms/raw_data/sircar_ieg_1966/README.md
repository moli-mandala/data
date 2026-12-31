# Sircar, *Indian Epigraphical Glossary* (1966)

D. C. Sircar, *Indian Epigraphical Glossary* (Delhi, Varanasi, Patna: Motilal Banarsidass, 1966):
technical terms, titles, taxes, coins and abbreviations found in Indian inscriptions. Citation key
`sircar1966ieg`.

## Source and scope

- Text: the typed and proofread edition of the Cologne Digital Sanskrit Dictionaries, `ieg.txt`
  in `iegtxt.zip` (version 2020; URL and SHA-256 in `import_source.py`). Licence **CC BY-NC-SA
  3.0**, © 2014 The Sanskrit Library and Thomas Malten. The file is not redistributed: the importer
  downloads it, or takes a local copy with `--zip` / `$IEG_ZIP`, and checks the hash.
- Page images used for checking: archive.org `indianepigraphic00sircuoft`.
- **Included:** 7,932 records: the glossary (pp. 1–387), Appendix I on privileges attached to land
  grants (388–408), Appendix II on Dravidian taxes (409–427), Appendix III on coins and weights
  (428–442) and the 23 entries added in the Addenda et Corrigenda (pp. 556–560). The digital edition
  has already applied the corrections printed there.
- **Excluded** (51 records, in the audit): English, Greek and Roman words and modern names used as
  headwords, and three records of the digital edition that repeat part of another.

## Records → rows

| audit status | records |
|---|---:|
| `installed` | 7,617 |
| `installed_no_gloss` (cross-reference or bare equivalent only) | 264 |
| `excluded_*` | 51 |

8,340 rows: 7,931 headword rows (a record used in two languages gets one row for each) and 409
variants, for alternate headwords and for "also spelt X".

- `Entry_Key` is `sircar1966ieg:<record number>`, with `:<Language_ID>` for a second language and
  `:v2`, `:v3` … for variants. `Source` gives the printed page.
- `Gloss` holds the first sentence of each sense and later sentences that add a meaning. Sources
  cited in brackets, cross-references ("Cf.", "See") and further discussion go to `Notes` or stay
  in the audit (`Left_Out`). A sense longer than 240 characters is cut at a clause boundary.
- Where the book explains a word only inside a longer one ("cf. *Hastavapra-haraṇī*, a district"),
  the gloss says so: "in Hastavapra-haraṇī: a district".
- `Etymology` holds what the book says about the origin of a word: "Sanskrit X", "corruption of X",
  "derived from Persian X". A word explained only in that way keeps the statement as its gloss, and
  so do abbreviations ("abbreviation of dramma").
- The importer makes no etymological links, because the book does not cite Turner or any other dictionary
  entry by number. 1,338 words were linked afterwards, in the etymology sidecar; see the
  [review](../../../../../source_checklists/20261231-origins-review.md).

## Language

Most articles are about Sanskrit words, and the book labels only the others, not always
consistently. The audit column `Language_Basis` says what each decision rests on:

| basis | meaning | senses |
|---|---|---:|
| `default` | no label: Sanskrit | 6,627 |
| `label` | language printed in the article | 739 |
| `form` | not labelled, but the shape of the word is Dravidian, Persian …; tagged `uncertain` | 324 |
| `corpus` | cited only from sources of one language (e.g. SITI for Tamil) | 192 |
| `crossref` | named in the article that refers to it | 18 |
| `text` | named in the running text | 13 |

The decisions other than `default` and `label` are in `languages.csv`. Vernacular terms cited only
from the inscriptions of Chamba State are Chambeali (`cam`). A label such as "Sanskrit-Tamil" goes to
the vernacular, and `Notes` keeps the label.

## Transcription

`conversion/sircar-ieg.txt` (Sanskrit, Prakrit, Pali) and `conversion/sircar-ieg-vernacular.txt`.
Sircar leaves long `e o` plain and marks short `ě ŏ`, so Sanskrit and Prakrit `e o` become `ē ō`
and `ě ŏ` become `e o`. In vernacular words he marks length only now and then, so plain `e o` stay
as they are. Persian, Arabic, Greek, Old Persian and Bactrian words keep his spelling. The book
prints anusvāra as `ṁ` where the digital edition has `ṃ`; `Original` has the book's letter.

## Corrections

`editorial.csv` holds 121 corrections to single records, each with its reason: brackets and
alternatives inside headwords written out, brackets that are missing or close too early, misprints
of the book, and typing slips of the digital edition. Slips in headwords were found by looking for words whose diacritics
disagree with other mentions of the same word or that break the alphabetical order, and each was
checked on the page image. Others probably remain, at well under 1 in 200 headwords. Slips in the
English were found with a word list.

## Seeded audit

`sample.csv` (seed in the manifest, 20 records, verdicts in `sample-review.csv`): **0/20 material
errors** against the page images. It is the fourth draw; each kind of error found before was
corrected in the whole book, and then a new sample was drawn:

| draw | material errors | found |
|---|---:|---|
| 1 | 1 | a language label the parser did not know |
| 2 | 0 | nothing, but the parser changed afterwards |
| 3 | 2 | a bracket that closes too early had put the meaning among the citations; the meaning of a compound had been given to the simple word |
| 4 | 0 | nothing material |

## Commands

```bash
python -I data/other/forms/raw_data/sircar_ieg_1966/import_source.py            # dry run
python -I data/other/forms/raw_data/sircar_ieg_1966/import_source.py --install
uv run pytest -q tests/test_sircar_ieg.py
```
