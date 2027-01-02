# Grierson, *A Dictionary of the Kashmiri Language* (1916–1932)

George A. Grierson, assisted by Mukundarāma Śāstrī, *A Dictionary of the Kashmiri Language, Compiled Partly
from Materials Left by the Late Paṇḍit Īśvara Kaula*. Bibliotheca Indica 229, in four parts (Calcutta:
Asiatic Society of Bengal, 1916–1932), xxiii, 1252 pp. Citation key `grierson1932kashmiri`.

## Source and scope

- **Text:** the digital edition of the Digital South Asia Library (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/grierson/>, 1,247 pages saved on 31 December 2026 and used with
  permission via the SARVA project. `articles.jsonl.gz` has the text of every article with DSAL's markup;
  the site's pages are not in this repository. `manifest.json` has the checksum of the saved copy.
- **Included:** all 21,163 articles: the dictionary (pages 1–1243) and its ADDENDA (pages 1243–1247). DSAL's
  text holds 18 articles of page 329 more than once; they count, but give one row each.
- **Excluded:** the preface, which was read for the letters and labels, and pages 1248–1252, the corrigenda.
  DSAL has worked them into its text and does not show them.
- **Pages:** DSAL's page numbers are those of the book. An article that runs over a page break stands on the
  page where it ends, so "p. 27, entry 1" may begin on page 26 of the print.

## Files

| file | what it is |
|---|---|
| `source.py`, `lemmas.py`, `definitions.py`, `parse.py` | cut an article into its words, their forms, grammar and meanings |
| `nagari.py` | compares the romanisation with the Nāgarī beside it and repairs one from the other |
| `joints.py`, `paradigm.py` | write out forms printed without their beginning, and the nine irregular verbs |
| `references.py`, `twins.py` | find the word that "see X" or "i.q. X" names; join words printed in two places |
| `grammar.py`, `abbreviations.py`, `citations.py` | labels as tags, abbreviations in full, the works quoted |
| `cdial.py` | finds the words that Turner took from this dictionary |
| `rows.py`, `import_source.py` | rows, links, audit and counts; the command |
| `corrections.csv` | by hand: 522 repairs of the text (`DSAL` → `Read_As`, with the reason) |
| `meanings.csv` | by hand: 456 meanings that the program cannot cut out of the text (blank: the text gives none) |
| `cdial-review.csv` | by hand: 276 decisions on Turner's words, each with its reason |
| `turner-words.csv` | the 3,438 Kashmiri words of CDIAL, copied from `data/cdial/cdial.csv` |
| `audit.jsonl.gz` | every article: its words, what became of each, repairs, text not used |
| `cdial-links.csv` | every one of Turner's words with the entry found for it, or the reason why there is none |
| `citations.csv.gz` | which works each word is quoted from, with the place |
| `sample.csv`, `sample-review.csv`, `report.json`, `manifest.json` | the seeded sample, its review, counts, checksums |

```sh
make ingest SOURCE=20261231-grierson-kashmiri
```

This needs neither the network nor the saved pages. The importer stops if a repair does not find its text
exactly once, or if a meaning or decision made by hand belongs to nothing. After a change of Turner's
words, run `import_source.py --turner --install`.

## From articles to rows

The 21,163 articles have 43,406 words and phrases that are followed by a meaning or a reference. 40,668 are
installed, 224 are joined to the same word in another article, and 2,514 are in the audit only, most of them
because they only send the reader to another article.

| what it is | rows |
|---|---:|
| words with an article of their own (`grierson-kashmiri:p<page>:e<number>`) | 18,703 |
| compounds printed in an article (`…:b<number>`, also below) | 11,378 |
| phrases | 8,471 |
| perfect participles | 1,070 |
| other words derived from the headword | 720 |
| past participles, masculine and feminine | 3,318 |
| case forms | 4,370 |
| other feminines | 3,767 |
| other plurals and verb forms | 330 |
| other spellings | 3,915 |
| | **56,042** |

- **Forms.** An inflected form that the book prints is a variant of its word, with the word's meaning and
  tags for the form. The book prints forms where they are not regular, so there is no complete paradigm.
- **Compounds and phrases** are derived from the headword of their article. 63 stand under both of their
  members and have two parents. A phrase inside a remark is a row only if the book gives it a word class or
  a Nāgarī spelling, and a meaning. Other examples are in the audit.
- **One link for a row.** Another spelling or a form of a compound is a variant of it and has no link of its
  own to the headword: the build would read a second link as a rival origin.
- **Spellings of other authors** (Elmslie, Knowles, Wade, Lawrence) are rows only where the book enters them
  as a word of their own. Those that it only quotes in brackets are in the audit.
- **References.** "See X" gives a variant if the two are spellings of one word; otherwise the word stays in
  the audit. After "i.q. X" (the same as X) a word has a row with X's meaning, and is a variant of X or has
  the note "Same as X". Doubt stays doubt: "Perhaps the same as X".
- **Words printed in two places** with the same spelling and meaning are one row; the audit names it for the
  other place. About 80 phrases that are explained in different words under both members stay two rows.
- **Words without a meaning.** 679 rows have none, because the book knows the word only from its phrases
  (*magar* 2, *ṭhī̃ṭh*).

## Columns

- `Form` is Grierson's romanisation, with his hyphens. Homonym numbers are only in the audit and in notes.
- `Native` is the Nāgarī spelling. 2,657 rows have none, mostly words quoted from other authors or given
  in Persian letters.
- `Gloss` is the book's English without references, examples and remarks. Abbreviations are written out, and
  so is the question mark before a doubtful meaning ("a certain bird, perhaps a lapwing").
- `Notes` has what does not fit elsewhere: "Same as X", "Second past participle", "Governs the ablative".
- `Etymology` has what the book says of the origin.
- `Source` is DSAL's page and the number of the article on it.
- `Tags`: the three conjugations are `Kashmiri-verb-class-1` to `-3`. A form whose spelling the book itself
  doubts is `uncertain`.
- The Sanskrit synonyms of the Paṇḍits are in the audit only.

## Sounds

Profile `conversion/grierson-kashmiri.txt`, after the table of letters (pp. xiv–xv). The less obvious ones:

| Grierson | Jambu | |
|---|---|---|
| ᵃ ⁱ ᵘ ᵘ̈ | the same | very short vowels, mostly at the end of a word |
| ᵃ̇, ᵉ̆, ᵒ | ᵊ, ᵋ, ° | very short vowels inside a word |
| ȧ ạ ö̆; ö | ə; ə̄ | अ॑, आ॑: *a* and *ā* changed by the vowel that follows |
| ü; ǖ | ü; ɨ̄ | अ॑ before ᵘ̈; ऊ॑ |
| ĕ ẹ̆ ë̆ | ɛ | |
| ŏ ô; ọ̆ | ɔ; o | |
| ʦ ʦh z; c ch j | ʦ ʦʰ z; c cʰ j | च़ छ़ ज़; च छ ज |
| sh; w | ś; v | |
| á é í ó ú | ā ē ī ō ū | only in words quoted from Elmslie |

The profile agrees with the one for Turner's Kashmiri words, which come from this book: of 2,901 words that
the two print alike all but one get the same display.

## Origins and links

- **Persian and Arabic.** Grierson uses Persian letters only "in the case of words borrowed from Persian"
  (p. ix), and says that Kashmiri borrows "freely from Persian, and (through Persian) from Arabic" (p. viii).
  Words with such a spelling, 3,790 rows, are `loanword loan:Persian`. Words that Turner derives from Old
  Indo-Aryan have it only for comparison (`Cf. Persian: …`).
- Another 78 rows are loans that the book names in words: Sanskrit 62, English 9, Hindi 6, Hindustani 1.
- **Turner.** The *Comparative Dictionary* (CDIAL) cites 3,438 Kashmiri words, nearly all from this book.
  2,929 were found again here, by spelling and meaning, and 82 more through the word they are formed from.
  They give 2,488 entries a link: 2,412 are inherited and 76 are loans in Turner's own words. The import
  added no link that Turner does not have. Two came later, *damölⁱ* 'stamping' under 6735 and *gazal* 'chimes' under
  4046; the sidecar says why. 234 words were not found, 94 are another word here, and 117 stand under
  two numbers, of which the better one was chosen.
- Grierson's own Sanskrit synonyms are translations, not etymologies, and were not used for links.

## Where a word is quoted

`citations.csv.gz` has 26,281 references for 15,276 rows, among them Lallā (L.V.), Kṛṣṇa Rāzdān (Śiv.), the
Rāmāyaṇa of Divākara Prakāśa (Rām.), Maḥmūd Gāmī (YZ.), Knowles's proverbs (K.Pr.) and Hātim's tales (H.).
A reference belongs to the form or meaning after which it is printed; references after "cf." are left out.

## DSAL's text against the print

- **The two spellings.** Romanisation and Nāgarī were typed separately. The program compares them letter by
  letter and repairs about 1,000 words from the other spelling or from the same word elsewhere. Frequent
  slips are a dot below typed after the vowel sign, ॒ for the halant (pp. 218–243, 1022–1035), a first raised
  vowel repeated for the last one, and blanks lost after raised letters.
- **The English** has some 65 typing slips, which `corrections.csv` lists. Doubtful places were looked up on
  DSAL's page images. On pages 905 and 979 the scan cuts off the first letters of headwords; they were
  restored from the alphabetical order.
- **Intended differences.** Where DSAL's text follows the corrigenda it differs from the page image, for
  example on pages 16, 18, 39, 165, 176 and 178.
- **Left as printed:** misprints of the book in Latin plant names and in the numbers of verses, and glosses
  such as "such a hole to occur", which refer to the phrase before.

## Reviews

Claude wrote the importer, read the doubtful articles and made the reviews below.

- 13 seeded samples of 40 rows, half of them headwords, were read against DSAL's text. The last one has no
  error (`sample-review.csv`). The errors of the earlier ones are in `manifest.json`; each led to a search
  for others of its kind.
- 209 rows, one table for each of 25 kinds of difficulty, are in the tests with all their fields.
- The English was searched for words that occur in no other DSAL dictionary, and for words joined or
  missing at a comma. Derived words were searched for those that share no consonant with their headword.
- All of Turner's words that the program could not decide were read in both books.
