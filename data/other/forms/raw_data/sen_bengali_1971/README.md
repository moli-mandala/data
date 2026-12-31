# Sen, *An Etymological Dictionary of Bengali* (1971)

Sukumar Sen, *An Etymological Dictionary of Bengali: c. 1000–1800 A.D.*, 2 vols. (Calcutta: Eastern
Publishers, 1971): the Bengali words found in texts from the Caryā songs to the end of the
eighteenth century, with their origin. Words of Sanskrit form are in it only when their meaning is
unknown to the Sanskrit dictionaries. Citation key `sen1971bengali`.

## Source and scope

- The text was read by OCR from two scans of different copies on archive.org (URLs and SHA-1 in
  `import_source.py`), each line twice, with a recognition model trained on lines of the book
  itself. Letters on which the readings disagreed, words that break the alphabetical order, etyma
  that no dictionary knows and all Persian and Arabic words (looked up in Steingass) were compared
  with the page images. On 109 lines read by hand, 0.14% of the letters were wrong before that
  comparison.
- The book is **in copyright** (© 1971 Subhadra Kumar Sen). This package holds lexical facts only:
  headword, short meaning, etymon, cross-references and the names of the texts cited. Sen's
  quotations, his translations of them, the page text and the scans are not in the repository.
- **Included:** all 15,198 printed entries, 14,647 of them in the main part (pp. 1–940) and 551 in
  the Addenda et Corrigenda (pp. 941–968). Sen's preface counts 14,891 entries.
- **Left out:** compounds, phrases and inflected forms that are quoted inside an entry.

| file | content |
|---|---|
| `records.csv` | the dictionary as a table, one line per printed entry; the input of the importer |
| `texts.csv` | the 159 sigla of texts, with author, date and period; 29 of them are cited in the book but missing in its list, and 12 are bare dates ("18c") |
| `corrections.csv` | 73 misprints corrected, as printed and as read |
| `audit.csv` | what became of each entry, with the basis of each link and the candidates that were not linked |

`Record` is the page and the place of the entry on it: `33.1` is the first entry that begins on
p. 33. An entry `….0` stands before the first one of its page.

## Records → rows

| audit status | records |
|---|---:|
| `installed` | 14,937 |
| `installed_no_gloss` | 77 |
| `merged_into_main_entry` (corrections of the Addenda) | 182 |
| `dropped_repetition` (Addenda) | 2 |

17,881 rows: 15,405 headword rows (an entry cited from both periods gets one for each), 1,438 other
spellings of a headword and 1,038 source words of other languages.

- `Entry_Key` is `sen1971bengali:<record>`, with `:OB` for the second period of an entry, `:v2`,
  `:v3` … for other spellings and `sen1971bengali:donor:<language>:<word>` for a source word.
  `Source` gives the printed page, and also that of the Addenda where these correct the entry.
- `Gloss` is Sen's meaning. An entry that only refers to another ("v. x") has the meaning of that
  one (`Gloss_From` in the audit), and a word that he explains by its grammar alone has that
  statement: "causative of avatara-". Remarks on the reading or the metre are in `Notes`.
- `Notes` holds the texts cited, the cross-references and variant readings. About 500 of the 4,978
  cross-references name a spelling that is not a headword of the book; they stay as printed.
- `Etymology` is Sen's statement with his abbreviations written out (Td. *tadbhava*, a word
  inherited from Sanskrit; Ts. *tatsama*, a Sanskrit word; Sts. *semi-tatsama*, one adapted to
  Bengali). A word in square brackets replaces "above" or "next". Where the Addenda give a new
  etymology, the old one follows as "[Main entry: …]".

## Period

Sen marks no language, so the texts decide: rows cited from the Caryā songs and their commentary,
the Dohākoṣas, Sarvānanda, inscriptions, Dharmadāsa, Vinayaśrī and the *Saduktikarṇāmṛta* are Old
Bengali (`OB`, 1,503 rows with their spellings), all others Middle Bengali (`MB`, 15,340). Undated
texts count as Middle Bengali, and so do the few of the nineteenth century. An entry without a
text of its own (549) takes the period of the entry that it refers to, or else Middle Bengali.

## Links

| link | rows |
|---|---:|
| inherited, `Parameter_ID`: Td. words | 3,496 |
| borrowed from Sanskrit, `Borrowed_From_Key` `id:<CDIAL number>`: Ts. and Sts. words | 1,494 |
| borrowed from a Persian, Arabic, Portuguese … word of this source | 1,096 |
| another form of an entry ("v. x", "var. of x") | 1,297 |
| derived from an entry (causative, feminine, with a suffix …) | 406 |

A row has one origin. An entry that has an etymon of its own and also refers to another entry, or
derives from it ("Caus. of x"), is linked to its etymon and names the other entry in `Notes` or
`Etymology`, because the build would take a second link for a rival etymology.

Sen gives Sanskrit etyma but, except in five entries, no number of Turner's *Comparative Dictionary*.
The numbers of 4,702 entries were assigned here by comparing his etymon with the headwords of
`data/cdial/` and the forms inside their entries. `CDIAL_Basis` in `records.csv` and `Link_Basis` in
the audit say how:

- `same form`, `present stem` (Sen has *ārādhaya-*, Turner *ārādhayati*), `headword` (the Bengali
  word is itself the Sanskrit one);
- `without the suffix -ka`: Sen sets up *\*aṅguṣṭhaka*, Turner enters *aṅguṣṭhá-*;
- `… homonym chosen by Turner's Bengali word` or `by meaning` where Turner has several entries of
  one form;
- `another form of the headword; assigned by hand` where Turner spells the word differently, prints
  Sen's form inside an entry, or Sen cites an inflected form;
- `derived from the headword; assigned by hand` where Turner enters only the base of a causative, a
  verbal noun or a word with another suffix;
- `one of the words that Sen names; assigned by hand` for alternatives and some blends;
- `etymon not printed, Turner has the Bengali word; assigned by hand`: 14 words that Sen labels
  "Td." and no more, among them *beṭā* and *bhula-*;
- `number cited by Sen`. One of the five is a misprint: 1748 for 9748 (747.12).

To find the links of the hand-made kinds, some 1,300 pairs were read: etyma that differ from one of
Turner's headwords only in spelling, and entries whose form and meaning are those of a Bengali word
in Turner. For 199 entries Turner has only other words of the same spelling. They are not linked, and
`CDIAL_Candidates` lists the numbers.

A link says that Turner has an entry for the etymon that Sen names, not that the two agree on the
word: where they differ, `Etymology` shows Sen's view. Where he gives alternatives, the first that
Turner has is normally the one linked. Words that Sen only compares ("Cf."), compounds with a base
of their own and etyma that Turner lacks are not linked.

1,812 more words were linked afterwards, in the etymology sidecar, and 185 links are corrected there; see the
[review](../../../../../source_checklists/20261231-origins-review.md).

## Transcription

`conversion/sen-bengali.txt` and `conversion/sen-bengali-donors.txt`. Sen writes `ṛ` both for the
vowel of Sanskrit words and for the Bengali flap; in `Form` the importer writes the vowel as `r̥`
(it is one where no other vowel stands beside it). His front matter explains the brackets and hyphens:

- a sound in brackets inside a word marks another form of it, *ar(a)gajā*: *aragajā* or *argajā*.
  The short form gets a row of its own;
- a final sound in brackets is lost in the modern language, *āchāṛ(a)*;
- a hyphen marks a suffix (*-āi*) or a verb root (*avatara-*), and a plus sign a member of
  compounds (*a+*, *+ha*).

`Form` keeps the brackets, and the profile reads the sounds in them.

Persian and Arabic words follow Steingass's letters; his *t* and *s* with two dots are `ṭ` and `s̤`,
*‘ayn* and *hamza* are `ʿ` and `ʾ`. Portuguese, French and English words keep their spelling.

## Corrections

`corrections.csv` lists the misprints that were corrected in headwords, etyma and meanings where
the entry itself, its place in the alphabet or the dictionary Sen relies on shows what was meant. In
addition about 80 misspelt English words were put right in the meanings, and the sense numbers of seven
entries that print "(i) … (i)" or "(ii) … (ii)". Doubtful words are kept as printed.

## Seeded audit

`sample.csv` (seed in the manifest, 20 records, verdicts in `sample-review.csv`): **0/20 material
errors** against the page images. It is the ninth draw. The eight before had one or two each, and
each kind of error was then searched for in the whole book and corrected before the next draw;
`manifest.json` lists what was found.

## Commands

```bash
python -I data/other/forms/raw_data/sen_bengali_1971/import_source.py            # dry run
python -I data/other/forms/raw_data/sen_bengali_1971/import_source.py --install
uv run pytest -q tests/test_sen_bengali.py
```

The scripts that read the scans and matched the etyma are not in the repository; their results are
`records.csv` and `corrections.csv`.
