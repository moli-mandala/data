# Mewaram's *Sindhi–English Dictionary* (1910)

Parmanand Mewaram, *A Sindhi–English Dictionary* (Hyderabad, Sind: The Sind Juvenile Co-operative Society, 1910;
688 pages). The title page calls it "A Dictionary in Sindhi and English". It is largely drawn from the collections of the
Rev. George Shirt, as the preface says, with words of the *Shāh jo Risālo*, scientific terms, homely words and learned
words added. Citation key `mewaram1910`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/mewaram/>, 688 pages copied on 31 December 2026. The pages are not
  redistributed: `pages.tar.xz`, SHA-256 `96592824b4eea2a17c6d21183366fa465966f4dd43edfd3cc4b7e05381680fc7`.
  `audit.jsonl.gz` repeats the text of every article, so the import runs without them.
- **Rights:** the book is in the public domain. DSAL offers its edition under CC BY-NC-ND, and the text is used with
  permission via the SARVA project.
- **Print:** corrected from a scan of the first edition, archive.org
  [`pyki_sindhi-english-dictionary-…-1910-…`](https://archive.org/details/pyki_sindhi-english-dictionary-compiled-by-paramananda-mewarama-1910-hyderabad-the-si).
  One picture shows two printed pages; page *p* stands on picture *p*/2 + 3.
- **Included:** all 17,139 headwords of DSAL, the Addenda (pp. 665–688) too.
- **Excluded:** title page, preface and the list of abbreviations. That list has one entry that the dictionary lacks
  ("OMISSION: ا A negative prefix answering to im, in, un, dis, etc.").

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command |
| `extract.py`, `articles.py` | read DSAL's pages, and put them right with `corrections.csv` |
| `parse.py`, `meaning.py`, `render.py` | cut an article into words, forms, meanings and references; the English as it is installed |
| `sindhi.py`, `readings.py` | transliterate; the vowels that the print leaves out, from `vowels.csv` |
| `model.py` | which word is a spelling, a form or a derivative of which |
| `turner.py`, `link.py` | what CDIAL has of Sindhi, and which entry a word belongs to |
| `rows.py`, `outputs.py` | rows, entry texts, sidecar, audit, sample, manifest |
| `corrections.csv` | by hand: 5,446 corrections of DSAL's text (see below) |
| `decisions.csv` | by hand: 1,225 decisions that no rule can take, each with its reason |
| `vowels.csv` | 10,769 words and phrases with vowels that the book does not print: how they are read, and from what |
| `links.csv`, `loans.csv` | by hand: 1,083 links to CDIAL and 61 words that have none; 164 Sindhi words that are loans, with the lender, nearly all by Turner's text |
| `turner-words.csv`, `turner-entries.csv` | copies of CDIAL's Sindhi words and of the meanings under their entries, from the tables that data's main gives after pull request 102 |
| `citations.csv` | the 47 words that the book marks as Shah Abdul Latif's |
| `audit.jsonl.gz` | every article: DSAL's text, the corrected text, its vowels, rows and links, and what has no row |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the seeded sample, the verdicts on it, counts and checksums |

The import stops if a correction no longer fits the text, and the tests fail if a decision, a link or a reading has no
effect. An article is named by DSAL's page and its number on that page: 275.1.

`where` in `corrections.csv` says what a line corrects:

| `where` | | lines |
|---|---|---:|
| a number | the Sindhi string with that number in the article, from 0; `›. ¶ ‹` starts an article that DSAL ran on | 3,540 |
| `inside` | DSAL made a headword of a word that stands inside the article named | 473 |
| `text` | the English as the book prints it | 444 |
| `spelling` | a misprint of the book itself, and what it means | 382 |
| `layout` | the book's words in the order that the importer expects; ` ¶ ` starts an article for the second of two words that the book explains in one | 595 |
| `join` | DSAL made an article of the end of a phrase | 12 |

`what` in `decisions.csv`:

| `what` | | lines |
|---|---|---:|
| `gloss` | the meaning of a word that the book only names, or explains in a way that says little by itself | 541 |
| `same`, `ref` | the word that a reference means: another spelling of this one, or another word | 215 |
| `split` | an article with several headwords and one reference: which word there each of them stands for | 44 |
| `parent`, `of`, `fem`, `pp` | the word that this one comes from or is a form of | 252 |
| `class` | the word class, where the label is missing, unclear or wrong | 113 |
| `brackets`, `sense` | what a word in brackets beside a word or a meaning is, and which meaning it has | 41 |
| `none` | the reference leads nowhere | 19 |

## DSAL's text and its corrections

Every Sindhi string was compared with a machine reading of the scan, and each of the 3,600 places where they differ was
looked at on the page. So were the headwords that stand out of the alphabet and the lines that the machine could not read.

- **Single words:** letters (ٻ/ب, ڪ/ک, ٿ/ٽ, ڻ/ٹ, ڏ/ڌ, گ/ڳ, ع/غ …) and above all vowel marks, which DSAL confuses, leaves
  out or puts on the next letter: 1,336 corrections change marks alone.
- **Turned-over line ends.** The book prints the end of a full line after "[" in the line above or below, beside another
  article. That happens some 2,050 times. About 65 of these pieces were typed into the wrong article or left out.
- **Strings in the wrong place.** On some pages (11, 54, 99, 155, 577–593 …) the Sindhi words of an article stand one
  place too early or too late against the English.
- **Lost headwords:** 56 short articles were typed into the article before them.
- **Spaces.** About 680 were put back or taken out. A space is there where the line ends, where the page shows a gap, or
  where the first word has its own ending; with a small gap only where the sense needs two words. Compounds that
  the book prints as one word stay one.
- **Lost signs:** about 100 dashes and commas between two spellings, and full stops after a Sindhi word.
- **English.** Most of its odd spellings are misprints of the book. They are corrected (`spelling`). DSAL has 58 wrong
  labels of word class, and 48 of them are "v. t." for "v. i.", because the dot of the *i* is broken.
- **Word classes of the book itself.** It prints "*a.*" for about fifty nouns and "*n.*" for about forty adjectives
  (ٻَگهُہ 'a crane', اَگهو 'weak, feeble'). `decisions.csv` puts them right.
- **Hidden words.** The inner edge of some pages lies in the fold, and the two thousand headwords there were looked at one
  by one. In 13 articles a word that is hidden or blurred is restored from the sense: 58.22, 59.17, 98.16, 99.6, 121.19,
  124.34, 144.13, 155.7, 161.12, 163.24, 315.13, 424.16 and 444.19. A few words at the fold rest on DSAL's typing alone
  (43.32, 113.16–24, 115.13–16).

An article that runs over a page break stands on the later page in DSAL, and so does its citation here. Page 30 is empty
there, because it holds only the middle of the article اَڻَ (31.1).

## The vowels

The book prints vowel marks "as guides": headwords have them, and the words inside an article mostly do not. Of the 33,523
forms, 22,941 can be read from the print alone. The others have a line in `vowels.csv`, which names the evidence:

| `evidence` | lines | tried on words that have their marks, right in |
|---|---:|---|
| `model`: a small letter model trained on the book's own marked words | 4,784 | 92–95% at a confidence of .95 or more, 82–85% from .9, 70–72% from .8, 59–61% from .6, 39–40% from .4, fewer below |
| `read`: decided by hand | 2,651 | |
| `article`: the headword or another word of the article has the marks | 1,710 | |
| `elsewhere`: another article has the word, with the same meaning or another one | 827 | four of five at .8 or more, half of all |
| `Turner`: CDIAL prints the word | 370 | 89% |
| `function word`: *jo*, *khe*, *karaṇu* and the like | 160 | 91–100% |
| `open`: a phrase in the entry texts where nothing decides; it has no transliteration | 267 | |

The 3,360 least certain readings were read through, and words made from a headword were compared with the marks of that
headword. A word is tagged `uncertain`, with the note "short vowels not printed, supplied by comparison", where the
confidence is below .8 (2,822 rows).

How the marks are read:

- **The light *i*.** The book writes a short *i* into many groups of consonants (*iqirāru*, *baxiśaṇu*, *bijulī*). It is
  kept, also where Persian, Arabic or Turner have none.
- **ي and و** without a mark can be *ī* or *e*, *ū* or *o*. They are read from the same word elsewhere. At the end of a word
  ي is *-ī* in nouns and adjectives, *-e* in adverbs, postpositions, finite verbs and most numerals, and in a noun before a
  postposition *-e* or, with a hamza, *-īa*.
- **A hamza in the tail of the last ي** stands for a short final vowel.
- **Nasals** follow Turner: a nasal vowel where the vowel is long or stands before a vowel, *v* or *h*, otherwise the nasal
  consonant of the stop that follows.
- **A letter with two vowel marks** gives two spellings of the word (32.23, 339.3).

## Articles → rows

| DSAL's articles | |
|---|---:|
| with rows | 17,059 |
| no row: a reference to a word that explains it there (27), or no meaning anywhere (17) | 44 |
| phrases only | 24 |
| the end of another article | 12 |
| | **17,139** |

| words of the articles | rows |
|---|---:|
| headwords (`p<page>:e<number>`; a further word of the same article has a letter, `e26c`) | 17,488 |
| words explained inside an article (`:derived:<n>`) | 9,572 |
| other spellings and forms of a word (`:variant:<n>`) | 3,484 |
| printed forms: participle, plural, feminine … (`:inflection:<n>`) | 252 |
| | **30,796** |

851 words are printed twice, as a headword and under another word, and have one row. 20 have no meaning anywhere and no
row. 1,877 phrases are entry texts.

- **Same word or another.** Two spellings are variants of each other if their letters largely agree. Otherwise
  the second gets a row of its own with the same meaning and the note "= X". So does a spelling that CDIAL has under
  another entry, because it has a link of its own (*nīru* beside *nīlu*).
- **"See X"** gives the word the meaning of X, as its variant if the two are spellings of one word. "See under X" joins
  it with the word that the article of X explains. An article with a meaning of its own stays a word of its own even if
  it refers to another one with the same letters: these are nearly always homonyms.
- **Derived words.** A word explained inside an article is derived from the headword if it contains the
  headword's letters, and it is then the longer of the two that is derived. The book does not say so itself. The headword
  is often the longer word, though. So a causative is derived from the simple verb beside it (*bhij̄āiṇu* 'to wet' from
  *bhij̄aṇu* 'to get wet', 78 words), and a word that leads to no origin from a word of its article that has one (*roka*
  'prevention' from *rokaṇu* 'to stop', 233 words). The audit says which words these are.
- **Irregular forms** belong to the word that the book names with them, however different their letters are: *saṭho* is the
  past participle of *sahaṇu* 'to endure'. A participle that CDIAL has under another entry than its verb has its own link and
  only names the verb in a note (*suo* 'heard' beside *suṇaṇu*).
- **Two words in one article.** The book often explains different words of one spelling together: *piu* 'father' and
  'sweetheart', *suā* 'animal that has just given birth' and 'dill'. Where CDIAL has only one of them, or has them under
  different entries, the article is parted by hand (347 articles, 391 new ones), so that each word has its own link, its own
  derived words and its own references.
- **Words that are only named** ("نِرالائيِ, n.") get a meaning that fits: 'singularity' beside *nirālo* 'singular'. The note
  says what the book says: "noun of *nirālo*". Some 400 words have their meaning in this way, and so
  do 15 causatives and passives: *ruāraṇu* is 'to cause to weep'.
- **Phrases** of several words are rows where the book gives them a word class, and entry texts where it does not. The
  entry text has a transliteration only where all its vowels are known.
- **Meanings** hold the English of the book, sense by sense, joined with `; `. Sindhi words in them are given in roman
  letters. Meanings that point to another one ("contents of the same") are worded in full.
- **Tags** come from the printed labels. L. S. is the dialect Lari, and Up. S. the new dialect `mewaram1910-upper-sind`. A
  label stands for the meaning or the spelling that it follows.
- **Keys and pages.** `Source` is `mewaram1910[p. 275, entry 1]`.

## Links

The book says little about origins. It calls 28 words corruptions of English ones and one "Biluchi" (tagged as loans), says of
136 that they come "from" another Sindhi word, and gives some 50 in a fuller or Persian spelling in brackets. All of this is in
`Etymology`. A word is linked to CDIAL where Turner prints the same Sindhi word (`link.py`):

1. as `links.csv` says: 1,083 links that were decided by reading both books, and 61 words that the next rules would link
   wrongly, mostly look-alikes;
2. if the spelling is the same and the meanings share a word. ٽ and ڊ also stand for Turner's *ṭr* and *ḍr*: the book's *puṭu*
   'son' is his *puṭru*;
3. if the spelling is the same and the meaning agrees with that of the entry or of its other words;
4. if several entries fit, the closest is the first choice, and the others are second choices in the sidecar. That is so
   for 60 words, and most of them stand under two entries in Turner's book too.

CDIAL files many loans among the inherited words. Where Turner's text says that the Sindhi word comes from another language
("H. → S."), it is a loan here, and its Hindi, Panjabi, Lahnda or Gujarati source is named. Nine more are loans by their
sounds: *kaljug̠u*, *nisco* and *sīlu* from Sanskrit, *kā̃cu* 'glass' and *nīlu* 'indigo', and with less certainty *jaraṇu* 'to burn'
and the lunar days *ḇārisi*, *terasi* and *cauḍ̠isi*.

| link of the row | rows |
|---|---:|
| under a CDIAL entry (`Parameter_ID`) | 4,545 |
| in the etymology sidecar: loans from a word of a modern language, and words with several origins | 162 |
| borrowed from a CDIAL headword (`Borrowed_From_Key`) | 40 |
| spelling or form of another row (`Variant_Of_Key`) | 4,597 |
| derived from another word of the dictionary, or made of two (`Derivation_Parent_Keys`) | 8,780 |
| none | 12,672 |

`Link_Source`, and `Source` in the sidecar, say who made a link. Claude Opus 5.6 made the decisions and the rules of this import,
so `claude-opus-5-6` stands wherever neither book has the link itself.

| who | when | links |
|---|---|---:|
| empty: the book itself | it gives the two spellings in one article, refers from one word to the other, names it ("*dim.* of") or explains the word in the article of the other | 12,790 |
| `CDIAL[5273]` | Turner has the same Sindhi word with the same meaning, or his text says that it is a loan | 3,467 |
| `CDIAL[2071];claude-opus-5-6` | the two books differ in spelling or meaning and reading settled it (`links.csv`), the meaning agrees with that of the entry only, or the loan shows by its sounds | 1,341 |
| `claude-opus-5-6` | the word hangs on another base than the one that it is printed under: on one in another article (182, `decisions.csv`), on the simple verb beside a causative or the word of its article that has an origin (311), or on the shorter word, where the alphabet puts the longer one first (94) | 587 |

The sidecar `data/other/forms/etymologies/20261231-mewaram-sindhi.csv` has 223 links. Links that are added to it later, for
words that have none here, follow after these, and the importer keeps them. Until a rebuild of the tables has registered the
words, their IDs follow from the order of the rows: if rows are added or taken out before that, delete the old links first.
The importer uses `turner_nepali_1931/match.py`; run it again after a change there.

On 2 January 2027 3,528 of the 12,672 words without a link got one in this way. The
[review](../../../../../source_checklists/20261231-mewaram-sindhi-review.md#origins-added-on-2-january-2027) says how.

## Transcription

`conversion/mewaram-sindhi.txt`. `Form` in the source file writes ḇ ḍ̠ j̄ g̠ for the implosives, and s̱ ḥ ẕ ṣ ż t̤ ẓ ġ for the
letters of Persian and Arabic words, so that every Sindhi letter can be told from the others. The profile turns them into
Jambu's ɓ ᶑ ʄ ɠ and into the sounds that they have in Sindhi (*s*, *h*, *z*, *t*, ɣ). Every installed form tokenizes without `�`.

## Seeded audit

`sample.csv` (seed `mewaram1910-review-9`, 20 articles) was compared with the page images: **0/20 material errors**
(`sample-review.csv`). Since it was drawn, articles with two words were parted (92.11, 36.19 and 73.11 of the sample among
them), and some word classes, readings and misprints were corrected. All rows that changed were read. Eight earlier rounds, 160 articles, found eight, and each kind
of error was looked for in the whole book before the next draw (`seeded_sample_history` in `manifest.json`): two words
mistyped by DSAL in the first round and one in the third, a reference that led to the wrong word, a link to the wrong one of
two entries, a lost space, a line end typed into the neighbouring article, and derived words under the wrong one of
two homonyms.

## Limits

- **Vowels.** See the table above: a word with the tag `uncertain` may well have another short vowel, and a small part of
  the supplied ones without the tag too.
- **Persian and Arabic loans** are not tagged, because the book does not mark them. Some 3,100 of the 9,144 words
  that have no origin yet are such loans.
- **The spelling is the book's.** Its light *i*, *-u* and *-a* endings and doubled letters are kept, and where Turner writes the same
  word without the *i* or the *r* of *ṭr*, the two rows under his entry look different.
- **Errors of DSAL that make another word** may remain where the machine reading failed in the same way. Without
  them the sample gives no error in 20 articles, which allows for several in a hundred.
- **Two words in one row.** Where CDIAL has neither of two words that the book explains in one article, they may still
  share a row.
- Two or more readings are possible at 76.6, 98.20, 102.12, 116.4, 164.10, 222.17, 338.2, 456.15, 516.28 and 523.11.

## Commands

```bash
uv run python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py                        # dry run
uv run python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --install
uv run python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --pages pages.tar.xz   # from DSAL's pages
uv run python data/other/forms/raw_data/mewaram_sindhi_1910/import_source.py --turner               # copy Turner's words anew
uv run python -m pytest -q tests/test_mewaram_1910.py
```

Deferred: the compiled tables in `cldf/` and the browser database, which the next rebuild and release bring up to date.
