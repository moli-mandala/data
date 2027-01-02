# Mewaram's *Sindhi–English Dictionary* (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/mewaram_sindhi_1910/README.md); this is the review.

| | |
|---|---|
| Source | Parmanand Mewaram, *A Sindhi–English Dictionary*, Hyderabad (Sind) 1910; the digital edition of Digital Dictionaries of South Asia (DSAL), 688 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the package has the text of the articles, not DSAL's pages |
| Citation key | `mewaram1910` |
| Installed | `data/other/forms/20261231-mewaram-sindhi.csv` (30,796 rows) and `.yaml`, `append_order` 119; its entry texts (1,968) and its etymology sidecar (223 links) |
| Package | `data/other/forms/raw_data/mewaram_sindhi_1910/` |
| Profile | `conversion/mewaram-sindhi.txt`, new |
| Tests | `tests/test_mewaram_1910.py`. The name does not say "sindhi", because `audit_source_ingestions.py` would list the file for the older source `20230524-sindhic` too |

## From articles to rows

DSAL has 17,139 articles. 17,059 of them have rows, 24 hold phrases only, 12 are the end of another article, and 44 send the
reader to another word and have no row. The rows are 17,488 headwords, 9,572 words that are explained inside an article, 3,484
other spellings and 252 inflected forms, 30,796 in all. 851 words are printed twice and have one row; for 20 the book gives no
meaning, and they are in the audit only. The audit has every article with its text, its corrections, its rows, the vowels that
were supplied and the links.

| rows | |
|---|---:|
| linked to CDIAL (4,605 inherited, 142 borrowed) | 4,747 |
| other spellings and forms of another row | 4,597 |
| derived from another row, or made of two | 8,780 |
| without a link | 12,672 |

## Decisions to review

- **The vowels that the book does not print are supplied.** For 8,700 rows one or more short vowels come from the headword, from another
  article, from Turner, from reading, or from a letter model. 2,822 of them are `uncertain` and say so in a note. Without this
  step the words inside the articles would have no transliteration at all.
- **The book's short *i* between consonants stays** (*iqirāru*, *baxiśaṇu*), also where Turner writes the same word without it.
- **Derived words hang on their headword.** The book prints them inside its article but does not say that they come from it. They
  are linked only if they contain its letters. Where the headword is itself the longer word, a causative hangs on the simple
  verb beside it, and a word without an origin on a word of its article that has one (311 words, which the audit names).
- **Irregular forms hang on the verb that the book names**, such as *saṭho* on *sahaṇu*, unless CDIAL has the participle under an
  entry of its own.
- **Articles with two words are parted.** The book often explains different words of one spelling together, such as *piu* 'father'
  and *piu* 'sweetheart'. Where CDIAL has only one of them, or has them under different entries, each has a row of its own, with
  its own link and its own derived words: 347 articles became 738. Every linked word with several meanings was read for this.
  Where CDIAL has neither word, they may still share a row.
- **About ninety word classes of the book are changed.** It prints "a." for about fifty nouns and "n." for about forty adjectives.
- **Links are Turner's.** No origin was added that CDIAL does not have for the same Sindhi word. New origins are a separate piece of
  work. 60 rows have a second choice in the sidecar, mostly because Turner himself gives the word under two entries.
- **Each link says who made it** (`Link_Source`, added on 2027-01-01). Where the book itself puts two words together, the cell is empty
  (12,790 links). 3,467 links are Turner's: he has the same Sindhi word with the same meaning. 1,341 are his entries too, but
  Claude Opus 5.6 settled by reading that the words of the two books are the same. 587 words hang on another base than the one
  under which the book prints them; that choice is Claude's alone.
- **Loans.** A word is a loan if either book calls it one: 133 rows by Turner's text, 28 that the book calls corruptions of English words and
  one that it calls Biluchi. Nine more are loans by their sounds: *kaljug̠u*, *nisco*, *sīlu*, *nīlu* and *kā̃cu*, and, marked as uncertain,
  *jaraṇu* 'to burn' and the lunar days *ḇārisi*, *terasi* and *cauḍ̠isi*. Persian and Arabic words have no tag.
- **Words without a meaning of their own** ("nirālāī, *n.*") have a meaning made from that of their base by hand, about 415.
- **Misprints of the book are corrected** (382), not only DSAL's typing errors; `corrections.csv` keeps the two apart.

## Languages and dialects

No new language: Sindhi (`S`) is there already. "L. S." is the dialect Lari, which Jambu has. "Up. S." is the new dialect Upper
Sind (`mewaram1910-upper-sind`, point: Sukkur).

## Quality

- Every Sindhi string was compared with a machine reading of a scan of the first edition, and the 3,600 places where the two
  differ were looked at on the page. The two thousand headwords at the inner edge, which the fold hides in part, were looked at one by one.
- Nine random samples of 20 articles were compared with the page images. The first eight found eight errors, each followed by a search
  for others of its kind in the whole book; the ninth has none (`sample-review.csv`, `manifest.json`). Three of its articles were
  parted afterwards.
- The 3,360 least certain supplied vowels were read through, and 645 derived words were compared with the vowels that their headword has.
- Whole classes of rows were read: words with rare pairs of letters, verbs, English words that no other article has,
  meanings that end in a function word or consist of them, derived words that share their meaning with another sense of the article, and
  Turner's Sindhi words that no row matched.
- The importer refuses a correction whose text is not there, and the tests refuse a decision, a link or a reading without effect.

## Build and tests

All stages of `make all` were run with this source on main at `e4232e09`, and the tables compared row by row with a build without
it (main at `41133c10`; what was merged in between touches the bibliography and the sound laws only).

- **Words and links.** `forms.csv` grows from 1,940,276 to 1,971,072 rows and `edges.csv` from 1,116,447 to 1,134,659. All new
  rows and links are this source's, and no older one changes. Sindhi grows from 5,796 to 36,592 words. Every link arrives with its
  right kind, and no word has a second, rival origin. `errors.txt` is empty.
- **Meanings.** 11,910 of the new words are linked to a concept. Six older words change theirs, because ambiguous English words are
  settled by comparing the words of all sources. Nepali *pāunu* 'bear (young)' goes from the animal BEAR to GIVE BIRTH, and Sinhala
  *baṭu* 'descended, set' from PUT to SET (HEAVENLY BODIES), which *maha-baṭu* gets too. Sindhi *cuṛaṇu* gets WEAR. Bengali *māṭo*
  'lacklustre, dull' loses BLUNT, and Shina *ṭíko* 'mole; point' loses TIP (OF OBJECT).
- **Sound changes.** The chain for Sindhi covers 10,824 words instead of 5,250. 2,295 of the 5,715 words of this source that it reaches
  come out exactly as they are attested (40 of 100); of the older words 45 of 100 do, as before.
- **Dates.** 48 words get one from *Shāh jo Risālo*, which the book names for them.
- **A second run** of the importer on the new tables gives the same files.

The whole test suite passes on the new tables: 5,919 tests, and 30 are skipped, because they need a book or a special build that is
not there. Afterwards five meanings were put right, whose last words the book prints beside another article (132.7, 132.9, 247.13,
247.15 and 247.17), one misprint of the book (293.9), and the notes of four uncertain loans. That changes no key, no link and no
ID. The final files were put on main at `b72122b4`, which has rebuilt tables. The tests of this source and those of the
sound profiles, dialects, checklists and ambiguous meanings pass there (294 tests), and so do `make check-sources` and
`profile_policy.py check`. The importer gives the same files there too.

## Origins added on 2 January 2027

The importer leaves 12,672 words without a link. Claude Opus 5.6 went through them and gave 3,521 an origin, after seven from a list of word
families. The links stand behind the importer's own in `data/other/forms/etymologies/20261231-mewaram-sindhi.csv`.

| | words | |
|---|---:|---|
| `derived` | 1,129 | formed from another word, mostly one of this book |
| `borrowed` | 957 | from Sanskrit, Hindi, Panjabi or English |
| `component` | 405 | made of two or more words |
| `reflex` | 687 | inherited |
| `variant` | 343 | another form of a word of this book |

135 of them are marked `uncertain`, 92 inherited ones among them.

- **How they were found.** The open words were compared with each other, with CDIAL and with the linked words of the other Indo-Aryan languages in
  Jambu. Programs ranked the proposals, and every one below the safest class was read.
- **Loan or inherited.** The sounds decide, and the importer's 4,605 inherited words and 142 loans show which sounds. Inherited words have ᶑ for *d* at the
  beginning, ɓ for *b*, *r* for *l* and *h* for *s* between vowels, *ṇḍ* for *ṇṭ* and *nd* for *nt*. A word that keeps the old sound is a loan. `Notes` gives
  the sound: "a loan: has d for ᶑ at the beginning".
- **How they were checked.** Three random samples hold up at 97 to 98%. The errors that they showed were looked for in all rows of the same kind.
- **What stays open.** 9,144 words. Some 3,100 of them are Persian or Arabic and are to lead to Steingass's dictionary; many others are names of
  plants, animals and castes.

## Not done here

- The compiled tables in `cldf/`, the generated checklist, `source_checklists/manifest.json` and `cldf/references.csv` are left to the
  next rebuild, and so is the browser database (gate 13).
- A word for which Turner names no Sindhi form has no origin, also where he has the word in neighbouring languages.
- *ḍ̠ẽbhū* 'hornet' stands under 5065, 'mark of punctuation', beside Turner's own Sindhi word: CDIAL's digital text gives his
  entry 5565 that number. Both move when the entry is renumbered.
- Persian and Arabic words have neither a tag nor a link, because the book does not mark them.
