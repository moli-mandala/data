# Maniku, *A Concise Etymological Vocabulary of Dhivehi Language* (2000)

Hassan Ahmed Maniku, *A Concise Etymological Vocabulary of Dhivehi Language* (Colombo: The Royal
Asiatic Society of Sri Lanka, 2000). Citation key `maniku2000`.

## Source and scope

- The digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/maniku/>, used by permission via the SARVA project. The
  261 pages were fetched on 2026-12-31. `manifest.json` has the address and SHA-256 of each; the
  pages themselves are not in this repository.
- **Included:** the whole vocabulary, pp. 1–261, 2,231 entries from *a* to *z*. It is a short but
  complete vocabulary.
- **Not included:** the introduction, references, guide to transliteration and list of
  abbreviations (pp. I–XXV). They were read for the letter values and labels below.
- DSAL has the text but no page images, so a doubtful letter can be compared only with the other
  script of the headword, with the rest of the entry and with other entries.

## Steps

| step | file | result |
|---|---|---|
| 1. pages to entries | `extract_pages.py` | `source_entries.csv`: 2,231 entries as DSAL has them, uncorrected |
| 2. entries to parts | `parse_entries.py`, `corrections.csv` | headword, label, senses, notes, related words, cross-references |
| 3. parts to rows | `import_source.py` and five tables | the source CSV and `audit.csv` |

The five tables hold every decision that is not made by rule: `glosses.csv` (4 meanings whose
wording cannot be divided by rule), `note_forms.csv` (419 forms that notes give), `components.csv`
(58 compounds), `links.csv` (1,477 words with CDIAL links or candidates) and `loans.csv` (480 other
loanwords). The importer stops if a line of a table fits no entry, if the two scripts of a headword
disagree, or if a word of the source text is in none of the rows of its entry.

## Entries, audit and rows

| kind (`audit.csv`) | rows | what it is |
|---|---:|---|
| `headword` | 2,231 | one for each entry |
| `variant` | 602 | dialect and spelling variants of the headword (`Variant_Of_Key`) |
| `word` | 202 | other words that an entry names: synonyms, words of single atolls, compounds with a meaning of their own |
| `old` | 25 | spellings of the Isdhoo Loamaafaanu, a copper plate of 1194, as Old Dhivehi (`OMd`) |
| `donor` | 77 | foreign words from which the headword was borrowed |
| `elsewhere` | 0 | 31 forms that have a row at another entry (`Parents` says where) |

3,137 rows. `audit.csv` has 3,168 lines: one for each row and each `elsewhere` form, with the printed
text, the corrections and the reason for the decision.

## Rows

- `Entry_Key` is `maniku2000:p<page>:e<number on the page>`; the other rows add `:variant:1`,
  `:word:1`, `:old:1` or `:donor:1`, numbered in the order of the source. `Source` is
  `maniku2000[p. 61, entry 6]`.
- `Form` is the source's Latin spelling in lower case and `Native` its Thaana spelling. Extra forms
  are printed only in Latin letters.
- `Gloss` keeps the source's words. Numbered senses are written `(1) …; (2) …`, with the label of a
  sense in brackets when it differs. Remarks that state no meaning are in `Notes`.
- A form of one atoll is a `variant`, with a gloss of its own if its meaning differs a little. If it
  means something else there, it is a `word`.
- `Notes` has the author's notes and cross-references. The rows of variants and other words repeat
  the sentence that names them; a sentence that only names variants is not repeated at the headword.
  `Etymology` has the list of related words as printed.
- `Tags` come from the printed labels, `num` for numerals, `loanword`, `compound`, and the atoll
  names. A word "used only in" an atoll has its tag, unless that holds for only one of its senses.
  Forms "in the south" or "in some areas" have no dialect tag, because no single place is named; the
  note says where they are used.
- Verb paradigms, plurals, the forms that a word takes "in a sentence", phrases with a verb
  (*is-nagaa* 'lift the head') and the number names of the old duodecimal system that add two
  numbers (*faahithi-asheh* '72 + 8') stay in `Notes`. They are forms or phrases, not further words.

## Relations

The author lists related words of other languages and does not say whether a Dhivehi word was
inherited or borrowed. His introduction only says that most words go back to Sinhala, Sanskrit and
Pali, that many come from Arabic, Persian and Urdu, and fewer from Portuguese, Dutch, English, Tamil
and Malay. A list of related words is therefore not taken as a claim of descent. The links are made
here, and `links.csv` says for each on what it rests:

| basis | relation | words | meaning |
|---|---|---:|---|
| `turner` | inherited | 426 | CDIAL prints the same Dhivehi word under this number |
| `same-words` | inherited | 403 | the Sinhala, Pali or Sanskrit words that the author names stand under this number, the meaning fits, and the form shows the sound changes of Sinhala and Dhivehi |
| `learned` | borrowed | 191 | the same match, but the word keeps long vowels, stops between vowels, consonant clusters or a learned final *-a* |
| `turner-loan` | borrowed | 64 | CDIAL prints the same Dhivehi word with "←" and an Indo-Aryan donor |
| `numeral-series` | borrowed | 57 | decimal numerals of a series that CDIAL marks as loans from northern India |
| `hindi-word` | borrowed | 47 | CDIAL lists the Urdu or Hindi word that the author names under this number |
| `relation-not-stated` | none | 289 | CDIAL has a word that the author names, or one close to it, under one or more numbers, but the form does not show which one is right or whether the word was inherited; the numbers are in `Candidates` |

- `loans.csv` marks 480 more words as loanwords: the author compares them with Arabic, Persian, Urdu,
  Tamil, Malay or European words, and none of the reasons above gives a CDIAL entry. Where he names
  a single language, the donor word gets a row and the borrowing a link to it (77 words). Where he
  names several, or Sinhala as well, he does not say which one was the source, so the word has the
  tag `loanword` and no link.
- 98 compounds are linked to their parts, both of which have a row: 57 headwords that the author
  explains as a compound, and 41 words named in notes. In three of them the parts take the place of a
  CDIAL link, whose number is then a candidate in the audit. *Ban'guraa* (p. 26) keeps its number,
  because CDIAL prints the whole word.
- So the 2,231 headwords are 826 inherited, 436 borrowed (359 linked to CDIAL, 77 to a donor word),
  57 compounds and 912 without a link, of which 403 are marked as loanwords.
- Old Dhivehi forms have the link of their headword. `note_forms.csv` gives another number, or
  `none`, where the old form is another word.
- An inherited word has its CDIAL number in `Parameter_ID`. A loan has it in `Borrowed_From_Key`
  (`id:13474`), because the build tags a loan with `>13474` in `Parameter_ID` as `marked borrowing`,
  and this author marks none.
- The importer writes the links from `links.csv`, whose lines are tied to source keys, so a new run keeps
  them. Links for 164 more words and two corrections were added afterwards, in the etymology sidecar; see
  the [review](../../../../../source_checklists/20261231-origins-review.md).

## Transcription

The author's Latin spelling is the official one of the Maldives, where *sh* is a letter of its own
and long vowels are written *aa ee oo ey oa*. It cannot be converted safely, because *lh*, *th* and
*dh* can also be two letters. `Phonemic` is therefore made from the Thaana spelling, letter by letter
after the author's guide (pp. XXI–XXIV), and `conversion/maniku-dhivehi.txt` turns it into the house
transcription. The phonemes are derived, not printed. Extra forms, which have no Thaana, are read
from the Latin spelling.

- ށ is *r̆*, as in CDIAL. The author writes *sh* and says that it is closer to an *r*.
- A final ށް or އް, both written *h*, is not pronounced as such but returns before an ending. The
  first is *r̆*, the second *ʔ*. In extra forms a final *h* has the value that it has in the headword
  or, in a compound, in the last part.
- A final ތް, written *iy*, is *t*: *raiy* 'red' is *rat*, with *rathuge* in a sentence.
- *n'* before *b d g* is a prenasalised stop: *an'bu* is *aᵐbu*. The importer repairs the places where
  the apostrophe stands before the *n* or after the stop.
- In the forms of 1194 *sh* is *ś*.
- Donor words have the author's spelling, with *ch sh kh w* written *c ś x v* by
  `conversion/maniku-donors.txt`. The English, Portuguese and Tamil ones are left as they are.

## Corrections

`corrections.csv` lists 267 changes in 249 entries, each with its reason: 55 in headwords and 212 in
the text. In 54 entries the two scripts of the headword disagreed. The place of the word in the
alphabet, its paradigm and other entries decided which was right, and mostly it was the Latin.
Doubtful readings that nothing confirms are left as printed: *genasfi* (p. 99, entry 4), *vihanne*
(p. 257, entry 1), *kadu-mas* 'fish' (p. 169, entry 1).

## Checks

`sample-review.csv` has the result for three random samples of 20 entries, compared field by field
with the text of the digital edition (`--sample 1`, `2`, `3`): no errors. All extra rows and all
glosses were also read in full, and the first and last pages, entries with labels inside the
meaning, homographs, and entries with DSAL's own `<?>` marks were looked at one by one.

The links were read twice. For the second reading every Sinhala, Pali, Sanskrit, Hindi and Urdu word
that the author names was looked up among the words of the same language in CDIAL, homonyms included
(CDIAL has *siddha* at 13401 and 13407, for example), and so was every Dhivehi word that CDIAL has.
That found one wrong link, 25 missing ones, and candidates that had only the spelling in common.

## Commands

```bash
uv run python data/other/forms/raw_data/maniku_dhivehi_2000/extract_pages.py PAGES_DIR   # only with the saved pages
uv run python data/other/forms/raw_data/maniku_dhivehi_2000/import_source.py             # dry run
uv run python data/other/forms/raw_data/maniku_dhivehi_2000/import_source.py --install   # or: make ingest SOURCE=20261231-maniku-dhivehi
uv run python -m pytest -q tests/test_maniku_dhivehi_2000.py
```
