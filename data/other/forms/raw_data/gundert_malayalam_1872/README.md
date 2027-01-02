# Gundert, *A Malayalam and English Dictionary* (1872)

H. Gundert, *A Malayalam and English Dictionary* (Mangalore: C. Stolz; London: Trübner & Co.; Basel:
Missionshaus, 1872; xviii + 1116 pp.). Citation key `gundert1872`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/gundert/>, 1,082 pages copied on 31 December 2026. The book is in
  the public domain. DSAL states no licence; its text is used with permission via the SARVA project. The
  pages are not redistributed: `pages.tar.xz`, SHA-256
  `2f510e79f2d9df7d24e3a14f8373ddc9240bacb178494f7c5b6818d9dd97912d`. Without that file (`--pages` or
  `$GUNDERT_MALAYALAM_PAGES`) the importer stops and says so.
- **Print:** the scan <https://archive.org/details/ldpd_8661431_000>; image = printed page + 19.
- **Included:** the whole dictionary, pages 1–1082: 9,291 articles and the words that they explain on the way.
- **Excluded:** the appendix with additions and corrections (pages 1083–1116), which DSAL's text lacks; the
  preface; the list of abbreviations (pages xv–xviii), except for the texts, which are in `works.csv`.
- **Not on the site:** Gundert's quotations, about 1.7 MB. The audit has the full text of every article.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, checks the result, writes everything that is not made by hand |
| `extract.py`, `english.py`, `malayalam.py`, `words.py` | read DSAL's pages, repair the text, romanise Malayalam script |
| `parse.py`, `labels.py` | cut an article into paragraphs, and a paragraph into words, labels, brackets, meanings and quotations |
| `book.py`, `parents.py` | every word of the book with its place, and the word that it is made from |
| `gloss.py`, `notes.py`, `remarks.py`, `etymology.py` | the wording of meanings, notes and Gundert's remarks on origin |
| `citations.py` | the texts that an article cites |
| `rows.py`, `links.py`, `outputs.py` | the rows, their links, sidecar, audit, sample and manifest |
| `corrections.csv`, `letters.csv`, `english.csv` | by hand: 1,028 repairs of single places (`find` → `replace`, with their kind), 189 repairs of signs that DSAL shows as `/?/`, and 420 English words that DSAL mistyped |
| `print.csv` | by hand, from the scan: the printed page of a paragraph where DSAL's differs, and its rank in print (`step` 0 main word, 1 sub-word, 2 word under a sub-word) |
| `runs.csv`, `beside.csv`, `kinds.csv` | by hand: 6,555 lines with words that a paragraph explains on the way, 1,787 words printed beside another word, and 173 kinds of plants and animals |
| `editorial.csv` | by hand: 10,338 decisions on single words (see below) |
| `origins.csv` | by hand: 1,228 remarks on origin that the rules did not read correctly |
| `links.csv` | 15,592 origins of 14,042 words in DEDR, DBIA, Turner, Jambu's own cognate sets or this dictionary, each with what was compared |
| `donors.csv` | by hand: 737 loans whose source Turner lacks, such as Persian and Portuguese words, with the place in Jambu that has it |
| `names.csv`, `capitals.txt`, `foreign.txt` | one spelling for each name in the meanings, words that keep their capital, and words of European and Semitic languages |
| `works.csv` | the texts that Gundert cites, with the spellings of their signs |
| `citations.csv` | 33,469 references from words to texts |
| `audit.jsonl.gz` | every article: its repaired text, the repairs, and the rows and remarks of each paragraph |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the last seeded sample and the verdicts on it, counts and checksums |
| `known-words.csv` | by hand: 1,025 facts about words that once were wrong or easily could be, such as their meaning, base word or entry; the tests look them up |

`data/other/params/20270102-malayalam-loan-donors.csv` has 95 records of source words that Jambu lacked: 64
Portuguese words, 58 of them with their page in Dalgado's *Portuguese Vocables in Asiatic Languages* (1936, `dalgado1936`),
24 English, six Syriac and one French. Gundert names those without a page himself, except for one that the Tamil Lexicon has.

## Articles → audit → rows

A DSAL article is a headword and the paragraphs below it (`¶`). Each paragraph and each word explained on the
way has one line in the audit.

| audit status | |
|---|---:|
| `word`: has one or more rows | 36,720 |
| `points to …`: only refers to another article, which has the word | 164 |
| `no word`: an example, a letter of the alphabet, a form without a meaning | 648 |
| | **37,532** |

| row | `Entry_Key` ends in | rows |
|---|---|---:|
| main word | `:e<n>` | 9,202 |
| word under a main word | `:sub:<n>` | 20,790 |
| word that a paragraph explains on the way | `:run:<n>` | 6,728 |
| another word with the same meaning, or the other gender, printed beside one | `:also:<n>` | 2,465 |
| another spelling or form of the same word | `:variant:<n>` | 1,702 |
| | | **40,887** |

A word that the book lists in two places keeps both rows. A word printed beside another one gets no row there
if it has one of its own elsewhere with the same meaning.

## Where DSAL's text differs from the book

- **Pages.** An article that runs over a page break stands on the page where it ends. DSAL's page 354 also
  holds articles of pages 359 and 360. `Source` gives the printed page on which the word itself begins.
- **Main words.** DSAL marks as headwords the 8,383 words that the book romanises. 1,620 more stand in DSAL's
  text as paragraphs of the article before. They were found by the margin and the size of the type on the scan
  (`print.csv`, step 0). `Entry_Key` keeps DSAL's place, `gundert1872:p<DSAL page>:e<number>:sub:<paragraph>`.
- **Divided words.** A word that the book divides at the end of a line has a blank in DSAL's text
  (`vēla kkuṟuppu`). The scan decides; a blank inside a line is the book's own.
- **Typing errors.** DSAL types ജൂ for ജു nearly everywhere, and often ര for റ, ക for കു or ക്ക, and a wrong letter
  below another. It loses the dot-reph, and at some 20 words the sign "S." for Sanskrit or types it "5." or "8.".
  Many of its errors in English are words too (`cup` for *cut*, `akin` for *skin*, `most` for *moat*).
- **Homonym numbers** of main words are missing in DSAL's text ("I, 2"), but other articles refer to them.

Misprints of the book itself stay, with the exception of a few that `corrections.csv` calls `print`.

## Modelling

- **`Form`, `Native`.** The Malayalam script is the source of both. `Form` is romanised by rule
  (`malayalam.py`) in the spelling of the Madras Tamil Lexicon, which the profile `gundert-malayalam`
  converts. The book's own romanisation (`γ` for intervocalic k, `δ`, `ǰ`, `č`) shows pronunciation and only
  served as a check. `Phonemic` is empty.
- **Abbreviated words** are written out. The book prints a part that it has just named as its first letters
  with a full stop, a dash or an apostrophe (`{vi. vātil}` under vilaṅṅu is vilaṅṅuvātil 'a gate across the
  road'). No doubled consonant is added that is not printed. Words of Kannada, Telugu and Tulu that the book only begins
  stay so, with a hyphen (cūṭuka: "Kannada *sū-*"), because they end otherwise than the Malayalam word.
- **Spelling or another word?** A variant is another spelling, pronunciation, contraction or minor ending of
  the same word. A word of another formation, a synonym or the other gender gets a row of its own with the note
  "= …" or "feminine of …" and its own origin.
- **`Gloss`.** Definitions only, with the book's numbers as `(1) …; (2) …`. Where the book says "= X", "id." or "see X",
  the meaning of that word is written out and the note keeps the reference. A meaning that needs the context of its
  article is completed ("such leaves" → "betel leaves"). The use of a sense stands before it: "(figuratively) …",
  "(in Palghat) …". A meaning that the book doubts ends in "(?)". English behind a quotation translates the quotation, so it
  is no meaning, unless the word has no other. 331 forms have none at all, mostly causatives and verbal nouns.
- **`Tags`** come from the printed labels: word class, `colloquial`, `poetic`, `honorific`, `archaic` for
  "aM." (ancient Malayalam), and sixteen regions and communities registered in `cldf/dialects.csv` (South Malabar 895,
  North Malabar 671, Palghat 276 …). One label behind two words belongs to both, but after "&", "or" or "also" only to
  the last. A label behind "= X" belongs to X if the article of X has it too. A label of one sense stands in the notes.
- **Loan tags** (`loanword`, `loan:Sanskrit` …) follow the first meaning. A word whose first meaning is Dravidian has none, even if another
  meaning is a loan (pāṇṭu), and a word made from another one has them only where the book names the language there.
  "H." is Hindustani, tagged `loan:Hindi`.
- **`Notes`** hold past tenses, equations, labels of single senses and cross-references.
- **`Etymology`** (13,849 rows) puts Gundert's remarks into plain sentences, also those that stand behind a meaning. "5." is *Tamil,
  Kannada, Telugu, Tulu* beside Malayalam, and "Tdbh." is *Tadbhava*. In "(X C. Te. = Y)" both words belong to Kannada and Telugu.
  A European word beside an Indian one is only compared (dēvan: "compare Latin *Deus*").
- **Latin names** have `ae` and `oe` for the book's ligatures, and cut species names are written out (Ind. → Indica).
- **Texts.** `citations.csv` gives every reference with the sign of the text, so that `attestations.py` can date the
  words (33,469 references, 19,214 words, 112 texts; the dates are in `data/texts/`).

`editorial.csv` has one decision per line, with a reason where it is not plain from the text. Its fields:

| field | decides |
|---|---|
| `gloss`, `gloss <n>` | the meaning, or that of the book's sense *n*; `=` copies the word that the paragraph refers to, `none` leaves it blank |
| `headword`, `spelling`, `also`, `apart` | which words a paragraph begins with, and their spelling |
| `parent`, `parent <run>`, `base <also> [<run>]` | the word that a word is made from: a place such as `258:1:0`, or `none` |
| `variant`, `same` | that a word is a spelling of another one, and of which |
| `note`, `literal`, `past`, `where` | the notes, the literal meaning, the past tense, labels of single senses |
| `labels`, `shared`, `without` | labels of the word; that one label belongs to several words (`all`, `last`, `1,2`); labels that belong to another word |
| `languages`, `loan`, `origin <run>` | languages, the lending language, a remark on origin |
| `own` | that the numbered senses of a paragraph belong to another word |
| `verb`, `verb <run>` | that a word is a verb |

The importer stops at a decision, repair or remark that has no effect.

## Links

Gundert marks Sanskrit, Arabic, Persian and other loans, gives cognates from the neighbouring languages, and groups
words under the one that they are made from. The links to DEDR, DBIA, Turner and Jambu's own cognate sets are Jambu's
addition (`etymology_provenance = mixed`).

| rows | |
|---|---:|
| made from another word of the book | 23,797 |
| compound of two words of the book | 435 |
| under an entry of DEDR | 5,291 |
| in a set of loans of DBIA or of DEDR's appendix | 321 |
| borrowed from an entry of Turner | 4,721 |
| several or uncertain origins | 1,032 |
| borrowed from a word of another dictionary or a record (`donors.csv`) | 737 |
| loan from a word that Jambu lacks (only the tags) | 1,277 |
| another spelling or form of a row | 2,259 |
| without a link | 1,017 |

**Who made a link.** What the book states has no maker; every other link names the version of Claude that made it.

- Links to DEDR, DBIA, Turner and Jambu's own sets stand in the sidecar, `data/other/forms/etymologies/20261231-gundert-malayalam.csv`
  (12,455 links of 11,365 words). Its column `Source` has the entry and then the version: `dedr[entry 1];claude-opus-5-6`.
  A set of Jambu's own has no book to cite, so the version stands alone.
- Links inside the book and those of `donors.csv` stand in the installed CSV. Its column `Link_Source` is empty where the book states the
  link, and otherwise has `claude-opus-5-6`, behind the work that has the source word (`steingass1892[p. 687];claude-opus-5-6`).
- The book states a base word by its order (the main word, the word before one that is set a step deeper, the word in whose
  paragraph another is explained), by a label ("CV." causative verb, "VN." verbal noun) or by its name: 21,364 of 24,232
  derived rows. It states every second spelling, and the source word of 606 of the 737 loans.

**Base words.** A sub-word is made from the word that it stands under or, if it begins with more of another word before it in the article,
from that one (naṭappunilam 'cultivated ground' < naṭappu, not < naṭakka 'to walk'). A word that begins with neither has a base only if its
label says so ("VN.", "CV."). A causative or verbal noun goes to the verb before it, also where a simple noun begins in the same way (oṭivu 'breach' <
oṭiyuka 'to break', not < oṭi 'groin'). 4,312 were set by hand, above all where a word is only spelled alike (vārijam 'lotus' is made from
vāri 'water', not from vāri 'rafter'). Where the main word is not the first part of a compound, the first part is its base. Main words have the base that the book
names behind them (laukikam "S. (lōkam)"), and words with a prefix or a lengthened first vowel have the simple word where the meaning
is plain from it (akīrtti 'want of fame' < kīrtti, kaumāram < kumāran), but not others (anubhavam, upadēśam).

**Dravidian words** (7,014 origins in DEDR). Most of DEDR's Malayalam words are Gundert's own. A word goes under the entry that
prints the same word with a meaning in common. Derived words are left to their base word, unless DEDR lists them under another
entry (kaṭalāṭi 'Achyranthes aspera', d1119, not kaṭal 'sea').

**Loans with an entry in Turner** (5,047 origins). The Sanskrit word is the one that Gundert names or that has the same form. Each
pair of meanings was read, because Turner often lists a namesake (attam 'evening' is ásta, not attā 'mother').

- Turner has nouns in the stem: naptā 'grandson' is his náptr̥, mahān 'great' his mahā́nt, śvaḥ 'tomorrow' his śvás. Malayalam writes l for a Sanskrit
  t or d before a consonant (ulpalam 'lotus', útpala).
- A word that he cites only inside an entry goes to that entry if it is a form of the same word with the same meaning (iṣu 'arrow'
  under iṣukā́), not if the entry is a compound of it.
- Verbs in -ikka go to his verb of the same form, and the nouns beside them too where he has only the verb (krīḍa < krīḍikka 'to play').
- Loans are never stored as inherited. A word that Gundert calls Sanskrit and DEDR Dravidian goes with DEDR, and `Etymology` keeps
  his view. Words that came through Hindi, Marathi or Portuguese have that language in their tags.

**Loans from other languages** (`donors.csv`). The Persian, Arabic, Hindustani, Portuguese, Marathi or English source word is looked up where Jambu has it:
388 in Steingass's Persian dictionary, 142 in Platts's Urdu dictionary, 38 in those of Molesworth and McGregor, 23 among the source words
of KEED and of Sen's Bengali dictionary, and 146 in records. `named` is `book` where Gundert names this word, otherwise `Claude`. Twelve loans come from
another word than the one he names, and the note says so: kavul 'agreement' is Arabic qaul, not qabūl. A compound that was borrowed whole has its
source word in place of a base word (paujdār 'general', Persian faujdār). 1,277 loans have only their tags,
because Jambu lacks the source word: 1,247 are Sanskrit words that are not in Turner, and 17 are Syriac.

**Several origins.** Gundert treats as one word what DEDR or Turner divides (mattu 'intoxication' and 'churn-staff', mukku 'corner', 'dip' and
'straining'). Such a word has several links, the entry of its first meaning first, with a note that says so. A comparison
("compare Sanskrit …") is no link and stays in `Etymology`.

`links.csv`: `origin` is `d1159` (DEDR), `dbia15`, `da42` (DEDR's appendix), `13574-2` (a numbered section of Turner),
`4832:Hindi` (Turner, borrowed through Hindi), `loan-dbia-38` (a lending word that Turner lacks), `j40` (one of Jambu's own sets), `p620:e2` (a word
of this dictionary) or `loan:Persian`. `basis` is `same word and meaning` (7,031), `another spelling` (336), `made from` (645)
or `read` (7,499: decided after reading both entries), and `evidence` is the word that it was compared with.

Thirty words that Tamil or another neighbour has too, and that no entry covers, are listed for Jambu's own cognate sets and not linked here (kolla 'yard
round a house', Tamil *kollai*).

## How it was checked

**Spelling.** DSAL's text was aligned word by word with archive.org's OCR of the same edition. About 4,500 words with a doubtful letter, 2,361 words
explained on the way, all page breaks and the margin of every paragraph were viewed on the page images. Later comparisons found what two readings of the same letters miss:

| compared with | read | typing errors |
|---|---:|---:|
| the book's own romanisation of about 8,900 headwords | 1,568 differences | 9 |
| Monier-Williams's Sanskrit dictionary, 9,830 loans and 858 spellings | 1,781 words | 37 |
| three open Malayalam word lists (the Datuk corpus, Wiktionary's titles, GNU Aspell), all rows | 2,554 words | 12 |
| the scan's OCR, words that stand only in remarks | about 2,300 words | 76 |
| the scan's OCR, language signs of 2,305 main words that had none | all | 27 |
| other OCR of 13,191 English words, and a list of 1,023 rare ones | all | 4 |

The dictionaries and lists only served to find doubtful words; nothing of them is stored here.

**Meanings and links.** Meanings were compared with DEDR's for the same words, and loans with those that the Tamil Lexicon, Kittel's Kannada and Gwynn's Telugu
dictionary have from the same source. The words of DEDR that no row reaches, the sub-words without a base (1,910), the words without a meaning (369), the
rows with several origins and all 737 pairs of `donors.csv` were read one by one. For the whole book, lists of one kind were read: short, long and cut-off meanings,
numbered senses against the numbers in the paragraph, words behind "also", "or", "&" and "=", labels, genders, proper names, references, abbreviated words,
base words, and places without a row.

The 1,277 words that then had no link were compared with 1.06 million words of the neighbouring languages, by the likeness of the spelling and by how rare
the shared words of the meanings are. All matches were read, and about 250 origins came out of it (kiriyāttu 'Justicia
paniculata' is Sanskrit kirātatikta, tammān 'large sail' Marathi damān). In return, 13,984 finished links were compared with those of the same words in the neighbouring languages. In 204
places these hang on another entry; all were read, and five links of Gundert's words were wrong.

**Random samples.** 40 words a round, each read in full on the page image, nineteen rounds. An error is *material* if a word, a meaning, a
link, a base word or a note is false or cut off, or if a definition of the book is missing. English behind a quotation is not a definition, and its absence
is no error (5,808 short ones stay in the audit only). A base word from the right family of words is no error either.

| round | right | what was wrong |
|---:|---:|---|
| 1 | 36 | an example behind 'part. pass.' read as the headword (939.6 vāsitam); a word that the book only refers to another one had no meaning (902.4 vaṭuvan); meanings behind an example or a dash were missing (572.2 nīṟal, 452.4 tiṇma) |
| 2 | 39 | Turner has the word under another spelling (947.2 viḍālam, his biḍāla) |
| 3 | 34 | a meaning cut off or too long, because an English word was read as a label or a label as English (862.1 mēlēṭam, 349.20 carvvaṇam, 700.2 peruku); a meaning behind an example was missing (683.2 pulimukham); base words that are only spelled alike (424.3 taṇṭēlan, 487.1 tēviyān) |
| 4 | 37 | senses given only as '= X' or behind a label were missing (62.8 avi, 544.1 nāyuṇṇi, 283.2 kūṭṭaṅkūṭuka) |
| 5 | 35 | words printed short, with a replaced part or behind a grammar label, had no row or a wrong base (979.2 vēṭṭakkariyan, 1075.2 svāmini, 287.1 kūṟṟāyma); a base word that is only spelled alike (616.2 parakkaḻi); the meaning of the causative use was missing (338.14 ghrāṇikka) |
| 6 | 38 | a meaning behind an example was missing (556.1 nirākarikka); one of two origins was missing (20.11 ati) |
| 7 | 38 | a meaning behind an example was missing (276.2 kulaṅkūṭuka); one of two origins was missing (348.15 caraṇam) |
| 8 | 36 | a region sign that is a word of the sentence cut off the meaning (432.3 taraṇan); a reference printed short was written out wrongly (354.10 cātikka); meanings behind an example were missing (993.1 vēnal, 125.1 uṭekka) |
| 9 | 38 | a base word that is only spelled alike (925.3 vaḻalatvam); the meaning of a compound given to its second part (308.11 koṟumpu) |
| 10 | 37 | a wrong correction of the English (86.12 āravāram); a word of another language read as a second spelling (288.15 kūḷam); a form that the book does not print (544.1 nīrnāyi) |
| 11 | 39 | the use as an auxiliary verb was missing (163.4 eḻuka) |
| 12 | 35 | typing errors of DSAL (547.3 nāḷkkunāḷ, 223.12 kaśukuśu); base words that are only spelled alike, or were missing (755.1 brahmiṣṭhan, 317.11 kōyamuttūr, 213.13 cevikāṣṭham) |
| 13 | 38 | a meaning behind an example was missing (759.1 bharikka); one of two origins was missing (782.4 mattu) |
| 14 | 40 | – |
| 15 | 39 | two of three origins were missing (824.12 mukku) |
| 16 | 39 | a verb whose only meaning is the translation of its example had none (559.1 nirōdhikka) |
| 17 | 40 | – |
| 18 | 39 | a numbered sense whose number is glued to the sign of a text was missing (81.8 ānayikka) |
| 19 | 40 | – |

Every kind of error was then searched for in the whole book, repaired, and given a test.

## Left out on purpose

These stay in the audit and have no row:

- words that stand only behind "=" and are not explained themselves (about 2,300), unless they have a label of their own or DEDR cites them, and
  synonyms in brackets behind a meaning (about 1,300);
- words that stand only behind "opp." or as an example ("as …", "f. i. …"), phrases, inflected forms inside quotations, compounds made for one verse;
- kinds and parts of a thing that are listed without a meaning;
- names of places and persons that only illustrate a word, or of which the book says only "a place".

## Run

From the git root. A fresh checkout first needs the large tables and the lists of addresses:

```bash
uv run python large_tables.py unpack && uv run python form_source_keys.py
uv run python data/other/forms/raw_data/gundert_malayalam_1872/import_source.py --pages pages.tar.xz            # dry run, half a minute
uv run python data/other/forms/raw_data/gundert_malayalam_1872/import_source.py --pages pages.tar.xz --install  # writes the files
```

The forms and the sidecar belong together: the sidecar names rows by permanent IDs that depend on their place in the
file until the first build has registered them. Always install both.
