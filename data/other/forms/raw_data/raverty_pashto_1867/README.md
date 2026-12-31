# Raverty, *A Dictionary of the Puk'hto, Pus'hto, or Language of the Afghans* (1867)

Henry George Raverty, *A Dictionary of the Puk'hto, Pus'hto, or Language of the Afghans; with Remarks on
the Originality of the Language, and Its Affinity to Other Oriental Tongues*. Second edition, with
considerable additions (London: Williams and Norgate, 1867). Citation key `raverty1867`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/raverty/>, 1,166 pages saved on 31 December 2026 and used with
  permission via the SARVA project. The book is in the public domain. `entries.tsv.gz` has the text of
  every paragraph as DSAL gives it; the site's pages are not in this repository.
- **Edition:** DSAL's own description says 1860, the date under Raverty's preface. The text is that of the
  second edition: it has the "considerable additions", and the pages agree column by column.
- **Print:** doubtful places were read from two scans of the same edition,
  <https://archive.org/details/raverty-a-dictionary-of-the-pukhto-pushto-or-language-of-the-afghans-1867>
  (complete) and <https://archive.org/details/adictionarypukh01ravegoog> (without columns 407–410).
- **Included:** the whole dictionary, columns 1–1092, and its Addenda, columns 1093–1166. A "page" of
  DSAL is one printed column. DSAL shows 21 of them as empty (91, 128–137, 269, 402, 595, 596, 806, 844,
  958–960, 1065); there one long article runs over the column, and DSAL files it where it ends.
- **Excluded:** the preface and the introductory remarks. They were read for the letter values and labels.

## Files

| file | what it is |
|---|---|
| `extract.py` | cuts the saved pages into `entries.tsv.gz` and applies the corrections |
| `transcribe.py` | reads Raverty's romanisation beside the Pashto spelling |
| `parse.py`, `entries.py`, `model.py` | split a paragraph into words, meanings, forms, remarks and phrases |
| `inflection.py` | which printed plurals, feminines and verb forms can be predicted |
| `rows.py`, `import_source.py` | rows, usage texts, links, audit and counts; the command |
| `corrections.csv` | by hand: 591 repairs of the text (`Typed` → `Printed`, with the evidence) |
| `editorial.csv` | by hand: 1,882 decisions on single entries, each with its reason |
| `forms.csv` | by hand: 159 printed forms that are regular after all, or are another word |
| `links.csv` | by hand: 360 links to older or foreign words, with the words of the book that supports them |
| `audit.csv.gz` | every paragraph: status, repairs, rows, forms left out, text not used |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts, counts and checksums |

```sh
make ingest SOURCE=20261231-raverty-pashto
```

This needs neither the network nor the saved pages. The importer stops if a repair does not find its text
exactly as often as it says, if a decision has no effect, or if a relation points nowhere.

## From paragraphs to rows

10,653 paragraphs: 10,584 have a headword, three go on from the one before, and 66 are not about a word
(59 on the letters of the alphabet, seven that only refer elsewhere).

| `Entry_Key` | rows | what it is |
|---|---:|---|
| `raverty1867:p<column>:e<number>` | 10,584 | the headword |
| `…:sub:<n>` | 2,866 | a word derived from it that has a meaning |
| `…:variant:<n>` | 1,159 | another spelling, or the other dialect's form |
| `…:synonym:<n>` | 170 | a different word given beside it with the same meaning |
| `…:inflection:<n>` | 361 | an irregular plural, feminine or verb form |
| `…:form:<n>` | 32 | a word printed like a form of the headword that is a word of its own |
| `…:word:<n>` | 141 | a word that the text of the entry names and explains |
| `…:sense:<n>` | 12 | a second word under one headword, with another pronunciation |
| | **15,325** | |

- **Regular forms have no row.** Raverty prints the plural of nearly every noun, the feminine of every
  adjective and seven tenses of every verb. 19,940 of these follow a rule; the audit lists them.
- **Variants.** "Also written X" gives a variant if X is romanised too, or else stays a note. A headword
  that the book calls a corruption or contraction of another one with the same meaning is its variant
  (75 words). So is a by-form of another gender (*tandara* beside *tandar* 'thunder').
- **Derived words.** 3,561 rows name the word they are made from. For the ones printed under it this
  follows from the text. For 378 headwords with an article of their own (*planedal* 'to widen', from
  *plan* 'broad') it was decided by hand; the endings are mostly *-edal, -avul, -ana, -alay, -tob, -tīā,
  -vālay, -galvī*.
- **Phrases** are usage texts of the entry (4,862 lines for 2,526 rows). A compound printed in two words
  is a phrase; one with a hyphen, or with a word class of its own, is a row.
- **Addenda.** An entry there that repeats a word of the dictionary keeps its own row.

## Columns

- `Form` is Raverty's romanisation, with a blank where the Pashto spelling has one. His other hyphens
  divide syllables and are dropped in the display. Two words have no romanisation in the book.
- `Native` is the Pashto spelling, in one code for each letter of the print.
- `Phonemic` is filled for 314 rows, where the Pashto spelling settles what the romanisation leaves open:
  ژ and ږ are both printed *j̱ẕ*, *æ* is a vowel or ع, and some digraphs have lost their line.
- `Gloss` has the meanings in Raverty's words, without the capital that begins each of them. A feminine
  or a variant without a meaning takes that of its word.
- `Notes` has his remarks and references, with `See X` in Pashto and roman letters.
- `Etymology` has what he says of the origin, written out: "corruption of Arabic افلاس".
- `Tags`: his classes 1 to 9 are the declensions of his Grammar, `Pashto-noun-class-1` to `-9`. An
  infinitive printed without a class is a `verb` if its meaning begins with "To".

## Sounds

Profile `conversion/raverty-pashto.txt`, after the introduction (p. xxiii) and the articles on the letters.
The less obvious ones:

| Raverty | Jambu | |
|---|---|---|
| ṯs̱, ḏẕ | ʦ, ʣ | څ, ځ |
| s̱ẖ, ś̱ẖ, ḵ́ẖ | ś, ṣ, x́ | ش, western ښ, eastern ښ |
| j̱ẕ | ź, or ẓ by `Phonemic` | ژ, ږ |
| ṟṟ, ṟṟṉ | ṛ, ṇ | ړ, ڼ |
| æ | ə, or ʿ next to a vowel | "short *a* and *ĕ* combined, but somewhat shortened"; also ع |
| a’h, a’ī, aey, ey | a, aī, ay, e | final ه, ئِي, يَ, ي |
| w | v | و |
| s̤ ṣ, ẕ z̤ ẓ, t̤, ḥ | s, z, t, h | letters of Arabic words that sound alike |

## Dialects

"W. and E. … refer respectively to the Western and Eastern pronunciation, and sometimes indicate that they
are used exclusively in those two divisions of Afghanistān" (p. xxiv). They are the dialects
`raverty-western` (502 rows) and `raverty-eastern` (442). The west is Kabul, Kandahar, Shorawak and Pishin
(column 95), the east what lies beyond the Khyber (column 180). A form with neither letter has no dialect
tag. The two points on the map, Kandahar and Peshawar, are approximate.

## Loanwords

A letter in the margin names the language of a word: A Arabic, P Persian, S Sanskrit, T Turkish, G Greek, H
Hebrew, C "Chaldaik", PLV Pehlavi. "Pure Pushto words are unmarked." These words, 4,454 rows with their
variants, have the tags `loanword` and `loan:<Language>`.

- **HI** marks words "found in Urdu as well as in Pushto, and probably taken from the latter". That is no
  loan into Pashto, so the row has no loan tag; `Etymology` says "marked HI, found in Urdu as well as in
  Pashto". At four places the book prints H for HI.
- **S** covers Indo-Aryan in general; many of his Sanskrit words are Hindi or Panjabi. `loan:Sanskrit` is
  his label.
- **Remarks in brackets** give the same tags: "(from P. …)", "(corrup. of A. …)". There is no tag if the
  remark only compares ("compare …" in `Etymology`), or if it belongs to one of several meanings ("Persian in
  the sense …").
- A remark behind the last form of an entry explains the headword.

## Links to older words

Raverty names foreign words but no roots, so nearly all links are Jambu's. `links.csv` gives the evidence
for each; 342 words have one, 18 of them with a rival.

| | links |
|---|---:|
| Proto-Iranian roots: Cheung 2007 quotes the Pashto word, with its meaning, under the root | 305 |
| Indo-Aryan loans: Turner names the Pashto word in his entry (29 words have no loan mark in Raverty) | 39 |
| Sanskrit words that Raverty names himself and CDIAL has as headwords | 16 |

A link stands on the simplest word: if Cheung quotes a verb that Raverty derives from a noun, it stands on
the noun.

601 more words were linked afterwards, nearly all of them loans from Indo-Aryan. They follow the links of
`links.csv` in the etymology sidecar, and the importer keeps them; see the
[review](../../../../../source_checklists/20261231-origins-review.md).

## DSAL's text against the print

- **Pashto spellings.** In every headword, form and phrase the consonants of the Pashto spelling were
  compared with the romanisation, and doubtful ones with the page image. Most of the 591 repairs confuse
  letters that look alike: ح and چ, ب and پ, ن and ت, ر and و. 477 were read on the image. 72 follow from
  the rest of the entry where the scan is not clear, and 42 are slips of the book that would keep a program
  from reading the entry. Other misprints of the book are kept.
- **Lost letters.** In the English text *æ*, *Æ*, *é*, *ê* and *à* became quotation marks, a circumflex and an
  ellipsis; they are restored. All 20 Hebrew, Syriac and Armenian words were missing, and so were about 25
  words behind "See".
- **Devanagari.** 14 of the 36 Sanskrit words were wrong, mostly ल typed as ख.
- **Another impression.** At 15 places DSAL's text differs from both scans and is the better one, for
  example at 47:4, 106:3 and 881:10. Six are labels: at 82:2 the scans have s.f. with a masculine plural, and
  at 140:8, 275:2, 564:2, 736:4 and 954:10 another declension. DSAL apparently typed from a later, corrected
  impression, so its text is kept there.

## Reviews

Claude read the entries, compared them with the page images, chose the links and made the reviews below.

- Three random samples of the finished rows, 60, 40 and 40, were compared with the page images. None has a
  material error (`sample-review.csv`; `sample.csv` is the third).
- 62 random paragraphs were compared with everything made of them. No word was missing.
- The spelling of all 20,627 displayed Pashto words was compared with the romanisation by program, and all
  1,806 remarks on origin were read.
- The 25,800 labels of gender, declension, word class and dialect were compared by program with the
  machine-read text of both scans, where 98% of them can be found, and every difference was read on the image.
- Before that, whole classes of rows were read through: irregular forms, synonyms, homographs, words without
  a meaning, and every paragraph with text that no part of the program had used.
