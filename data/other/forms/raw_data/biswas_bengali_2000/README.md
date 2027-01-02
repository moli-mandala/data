# Biswas, *Samsad Bengali-English Dictionary* (3rd edition, 2000)

Sailendra Biswas, *Samsad Bengali-English Dictionary*, 3rd edition, revised and enlarged by Subhas
Bhattacharya with Ramen Bhattacharya (Calcutta: Sahitya Samsad, 2000). Citation key `biswas2000`.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/biswas-bengali/>, 1,064 pages copied on 31 December 2026. DSAL
  states that all rights are reserved ("Copyright 2000 by Shishu Sahitya Samsad"); the text is used with
  permission via the SARVA project. The pages are not redistributed: `pages.tar.xz`, SHA-256
  `c648fbc85f641d6ed47cf1e8e21f5fc3a9bd1e675173601560e9d913dd7ca901`. Without that file (`--pages` or
  `$BISWAS_BENGALI_PAGES`) the importer stops and says so.
- **Print:** DSAL has no images of this book. The text was compared with a
  [scan of the 2nd edition](https://archive.org/details/dli.scoerat.13403samsadbangali-englishdictionary)
  (1982, printing of 1995), which lacks about 20 pages. A difference can be a change of the 3rd edition, so
  the scan only confirms a correction where DSAL's text cannot be right.
- **Included:** the whole dictionary, pages 1–1064, all 24,250 articles.
- **Excluded:** the front matter, and the appendices on the printed pages 1065–1093, which DSAL does not
  have. Those with names of birds, animals and plants (III to V) and with administrative terms (IX) would
  be worth adding from a scan of the 3rd edition.
- **Page numbers** are DSAL's, which are those of the book. DSAL files an article that runs over a page break
  on the page where it ends, so the first article of a page can begin on the page before. For the same reason
  twelve pages show no article at all (108, 179, 180, 394, 475, 534, 535, 693, 848, 849, 909, 996).

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: reads the pages, writes everything below that is not made by hand |
| `extract.py`, `repair.py` | cut the pages into articles, correct DSAL's typing errors |
| `parse.py`, `labels.py`, `meaning.py` | cut an article into its words, meanings, references and examples; the abbreviations |
| `letters.py`, `romanise.py` | the roman spelling, made from the Bengali script |
| `book.py`, `words.py`, `relations.py`, `likeness.py` | which words belong together, and what a word takes over from the one that it refers to |
| `rows.py`, `link.py`, `outputs.py` | rows and entry texts, origins, audit and manifest |
| `corrections.csv` | by hand: 2,396 corrections of the text (`find` → `replace`, with the reason) |
| `editorial.csv` | by hand: 1,228 decisions on single words, each with its reason |
| `spelling.csv` | by hand: 1,022 decisions on the roman spelling |
| `sanskrit.txt`, `recorded.csv` | 5,737 words that keep their vowels as Sanskrit words; 81 spellings from a recorded pronunciation |
| `links.csv` | 7,644 words with their origin, the word that they were compared with, and the reason |
| `candidates.csv` | 3,908 comparisons that gave no link, 105 of them marked `doubtful` |
| `audit.jsonl.gz` | every article: the checksum of DSAL's text, its corrections, status, rows, links, and the entries considered and left out. The text itself is not in it, because of the rights |
| `sample-review.csv`, `manifest.json` | the verdicts on the random samples, counts and checksums |

## Articles → audit → rows

| article | audit status | articles |
|---|---|---:|
| with a meaning of its own | `entry` | 21,026 |
| `var. of X`, `coll. corrup. of X`, `fem. of X` … | `variant` | 2,409 |
| `same as X`, `see X` | `reference` | 786 |
| its word already has a row in the article of another word | `merged` | 29 |
| | | **24,250** |

| row | `Entry_Key` ends in | rows |
|---|---|---:|
| the word that an article is about | `:e<n>` | 24,221 |
| a word that is explained inside the article | `:sub:<n>` | 20,622 |
| another word with the same meaning in one heading | `:synonym:<n>` | 3,322 |
| another spelling beside one of these words | `:variant:<n>` | 1,454 |
| a feminine, plural, participle or other form that the book names | `:inflection:<n>` | 1,496 |
| a word that refers to several homonyms: the second and later ones | `:homonym:<n>` | 107 |
| a word in "(also X)" | `:also:<n>` | 96 |
| | | **51,318** |

## Modelling

- `Entry_Key` is `biswas2000:p<page>:e<number on that page>`. `Source` gives the page and the headword,
  `biswas2000[p. 297, s.v. gadā]`, with the number of a homonym raised (`a¹`).
- `Native` is the printed Bengali script, corrected. `Form` is made from it (see [below](#roman-spelling)).
- **Words inside an article** (`~যুদ্ধ` in the article গদা: *gadājuddha* 'a fight with maces') name the word that
  they are formed from in `Derivation_Parent_Keys`. Of several headwords that is the nearest one (*gopīcandan*
  from *gopī*, not from *gopinī*). A word that stands in the articles of both its parts has both (106 rows). A
  word that does not contain the headword has none, and 44 were set by hand. Where an article joins
  derivatives of one Sanskrit root, all hang on its headword (*abalokita* 'observed' on *abalokan*
  'observation').
- **Several words in one heading.** Spellings of one word are variants (*āṭpiṭhe, āṭpiṭe* 'efficient in
  everything'); different words with one meaning stand alone, each with a row and an origin of its own (*sīsak,
  sīsā* 'lead').
- **References.** `var. of X` takes the meaning of X and hangs on it with `Variant_Of_Key` and the tag
  `alternate`; what kind of form it is stands in the notes ("poetic corruption of"). `same as X` and `see X`
  mostly name another formation or a synonym. The word then has a row of its own with the meaning of X and
  the note "same as X", and is a variant only if it is the same word in another spelling. A reference to
  several homonyms gives a row for each of them. Ten references still had the number that a homonym had in
  the 2nd edition.
- **Feminine, plural and other forms** hang on their base word, with the note "feminine of X" and its meaning
  in the word class where the form stands. The English feminine is used where the book prints it ("a king
  (*fem*. a queen)"), and senses that only fit a man are left out by hand.
- `Gloss` has the meanings with the book's abbreviations written out, the word classes in the order of the
  article. A label that covers only some of the meanings stands before them in brackets, "the eye; (poetic)
  sight". 63 rows have no meaning, because the book gives none; their notes say to which word it refers.
- `Tags` come from the printed labels: word class, gender, form, and the register where it covers the whole
  word. "High Beng." and "for." are `formal`, "ind." and "vul." `vulgar`, "coll.", "pop." and "sl."
  `colloquial`. 227 rows have no tag, because the book prints no word class. A word class that does not fit
  its meaning ("*n*. angry") is corrected.
- `Notes` holds the references, what a form is, and remarks on use.
- `Etymology` is empty: the book gives no etymologies.
- Phrases, sayings and examples go to the entry texts (`usage`, 7,423), one line each, in both scripts.
  15 of them stand in the book under another word than the one that they belong to; the text names that article.
- **Articles that DSAL ran into the one before** are set apart: লাভ 'profit' (in লাবণ্য 'grace', 927.21), ওয়াকিফ
  (189.33), ব্রহ্মা (801.2), উল্লোল (172.17), নাবি (564.11) and -মুখা (871.5). They keep the page and headword
  of DSAL's article in `Source`.

## Roman spelling

DSAL's own roman spelling writes a vowel after every consonant (`akaṭhina` for *akaṭhin*), so it is not used.
`romanise.py` makes the spelling from the script, in Turner's letters for Bengali; `conversion/cdial.txt`
then converts it. Long ī and ū, ś, ṣ and s, ṇ and n are kept as the book writes them.

| script | here | |
|---|---|---|
| ব after another consonant | v | *bidvān*; b where a compound is divided (*jagadbikhyāta*) and in *udbigna* |
| য, য় | j, y | *juddha*, *priya* |
| ওয়া | oyā | *oyākaph* |
| অ্যা | ä | *äsiḍ* 'acid'; a yă after a consonant stays *yā* |
| ং | ṅ | *bāṅlā* |

**The vowel that the script does not show** is written where it is spoken: *kaṭhin*, but *nata*; *pāglā*, but
*agaṇanīya*. The main rules:

- A last vowel is silent after one consonant (*atīt*) and spoken after two (*karma*), after *h* and *ṛh*
  (*bibāha*), in Sanskrit participles (*nata*, *kr̥ta*) and comparatives (*dūratama*), in *-iya* and *-eya*, and in
  words of one syllable with *r̥* (*tr̥ṇa*). Finite verbs and some common words keep it (*hala* 'became', *baṛa*).
- A vowel between two syllables is spoken in Sanskrit words (*bicāraṇīya*) and mostly silent in others.
  `sanskrit.txt` lists the words for which this decides the spelling. It was made with the headwords of
  Monier-Williams's Sanskrit dictionary ([Cologne edition](https://www.sanskrit-lexicon.uni-koeln.de/)) and edited by hand.
- A compound is spelled like its parts. The first part keeps a last vowel that is spoken when the word
  stands alone, and most Sanskrit ones keep it before a cluster (*paṇḍitaprabar*) or when they have two letters
  (*janagaṇ*).

Two sources that write the spoken vowels were used to check this. **Wiktionary** (CC BY-SA 4.0) gives the
pronunciation of many words: the last vowel agrees in 2,565 of 2,598, inner vowels in 1,872 of 1,929. `recorded.csv`
takes over 81 spellings from there. **Sen's** *Etymological Dictionary of Bengali* marks a silent last vowel with "(a)": 2,623 words
agree, and what differs is nearly always another word that is spelled alike.

## Links

The book has no etymologies. **All links are Jambu's own**, made by Claude Opus 5.6, and the citation says so
(`etymology_provenance`). `links.csv` has them one by one, with the word that decided it.

| basis | what it rests on | words |
|---|---|---:|
| `turner` | CDIAL lists the Bengali word itself, or a word from which Bengali formed this one | 2,832 |
| `sanskrit` | the word is spelled like a Sanskrit word in CDIAL, and the meanings fit | 3,930 |
| `sen` | Sen gives this origin for the same word | 822 |
| `jambu` | Sen has the word without an entry of CDIAL, and Jambu [had found one](../../../../../source_checklists/20261231-origins-review.md) | 60 |

They count in this order: Turner's own number stands before Sen's, and Sen's etymology before a likeness to
Sanskrit. 2,837 words are inherited, 4,254 are loans from Sanskrit and 450 from other languages, and 103 are formed from
a word that Turner lists. Where Turner or Sen is not sure himself, the word has the tag `uncertain` (13 words).

**Turner's Bengali words** are in an older spelling (*-āna* for *-āno*, s for ś, long ī and ū). All 4,526 were
compared with the book. A word that Bengali has formed from one of them, such as a verbal noun in *-an*, is `derived`
from Turner's entry (*dekhan* 'seeing', from *dekhā*). The links follow his table as it is since 1 January 2027 (data PR 85),
which has his words and meanings as the book prints them. 34 links were corrected when they were compared with it.

**Sanskrit words.** Turner names many of them only inside an entry: *utsuka* 'eager' under \*utsukya (1886),
*cakita* under \*cakyatē (4537). A word is linked to such an entry if it is a form of its headword, of its base or
another formation with the same prefix and root, and if the meaning fits; or if Turner's starred headword only
renews the compound (*nirgr̥ha*, \*nirghara 7315). It is not linked if the headword is a negation or another
compound of it, or if only the root is named. 18 words go to Sanskrit sources that CDIAL lacks and Jambu has as
donors of Dravidian loans (*akram*: `loan-dbia-3`).

**Loan or inherited?** The book does not say, and Turner lists many loans without a remark. A word is a loan if

1. Turner calls it one, in his table or in his text, or
2. Sen calls the same word only "tatsama" or "semi-tatsama" ("tatsama, tadbhava" counts as inherited), or
3. it is spelled exactly like the Sanskrit word and has a sound that inherited words lose: ṇ, ṣ, ḥ, r̥, ī, ū, a
   single stop or *m* between vowels, or a cluster.

A word that is spelled exactly like a Sanskrit one, and that Turner does not list for Bengali, is a loan too, unless
Sen calls it tadbhava and no such sound speaks against it (*dān* 'gift', *gol* 'round', *bāsan* 'vessel'). Loans
have `Borrowed_From_Key` and the tags `loanword loan:<Language>`, and so have their variants, but not the words
that Bengali formed from them.

**Persian, Arabic, Portuguese and other source words** come from Sen (427 loans). They are rows of Sen's file, so
`Borrowed_From_Key` has their key there (`sen1971bengali:donor:Pers:tā`), and they carry Sen's page. 22 loans lead to the
Hindi or Punjabi word that Turner or Sen names.

| link of the row | rows |
|---|---:|
| under an entry of CDIAL (`Parameter_ID`) | 2,470 |
| borrowed from a Sanskrit word (`Borrowed_From_Key`) | 4,119 |
| borrowed from a source word that Sen names (`Borrowed_From_Key`) | 427 |
| in the etymology sidecar (679 links) | 628 |
| other form of a word (`Variant_Of_Key`) | 6,226 |
| formed from another word (`Derivation_Parent_Keys`) | 22,429 |
| none | 15,019 |

The sidecar has what the forms table cannot hold: links that Sen or Jambu gave, with their citation; words under two or
three entries (49); words formed from one that only Turner lists; Hindi and Punjabi source words; and loans from the
sections `97-2x`, `12958a-2` and `7799q-2`, whose numbers a build drops from `Borrowed_From_Key` without an error. Its IDs
follow from the order of the rows, so run the importer again after any change to them.

A word that was compared and not linked is in `candidates.csv` with the reason. 105 cases are `doubtful`. Some of them
could be decided by somebody who knows the word: *basti* 'slum' (Sanskrit *vasati* or Hindi *bastī*), *śakta* 'hard'
(Sanskrit *śakta* or Persian *sakht*), *khād* 'alloy', *khappar*, *ḍol*, *āman* 'winter rice'.

**Compared with Sen's words.** 1,230 linked words are also in Sen's dictionary with a similar meaning and an entry of
CDIAL. 1,113 lead to the same entry. The others were read: nearly always a noun meets a verb there, Turner's own
number differs from Sen's, or Turner has two entries for the word.

## Corrections

2,396 places are corrected in `corrections.csv`, and some groups of letters by rule in `repair.py`. In about 700 cases the
reason says that the printing of 1995 has the corrected reading.

| what was wrong | places |
|---|---:|
| Bengali letters: a wrong, missing or exchanged sign, another word, lost beginnings of words (pp. 289–291, 435–436, 696–699) | 890 |
| English words ("enchatment", "Goddes", "of" for "or") | 528 |
| commas, semicolons, full stops, brackets | 489 |
| hyphens and blanks | 254 |
| a dropped ~, the sign for the headword | 100 |
| bold, italic or raised type | 47 |
| the digit 0, which DSAL's text has lost everywhere ("a maund = 4 seers" for 40) | 31 |
| word class or label | 39 |
| several of these | 18 |

By rule: DSAL types স্হ, ন্হ, ন্ক, ক্ক for স্থ, ন্থ, ঙ্ক, ক্ব, and ন্ড, ন্ঠ, ন্ট also where a Sanskrit word has ণ্ড, ণ্ঠ, ণ্ট.
`repair.py` lists the words that really have the dental letters.

They were found by comparing the English words with word lists and the whole text with a machine reading of the scan,
by the alphabetical order of the headwords, by the words that refer to them, by comparing compounds with their parts, and
by lists of every label, sign and rare spelling. Clear misprints of the book itself are corrected too, in English words and
word classes, and the reason says so. **The book's Bengali spelling stays**, also where it is unusual. The scan has these, too:
তিরস্কারিণী, পরামর্ষ, তেজপক্ষ, পেটেল, গর্ভপরিশ্রব, নিবদ্ধীকরণ, তনুকরণ, অপঞ্জরী, খট্বাশ, খুঁঞা, বঁদে, সম্বোধা; and in references to a word that has
another spelling in its own article, আঁদিসাদি, বন্ধুলী, ভূসা, আসাবাহী, সুন্দ, আসিল, সূঁচকে. Only the 3rd edition has ঐকান্তিকে, কিঞ্জলক,
পাদাচার, বাঁধাছাদা, মধুচন্দ্রমা, হুলুস্থুলু, হীনমন্যতা, ভব্যিযুক্ত.

## Seeded audit

Random samples of 20 articles were read against DSAL's page, with every word, meaning, note, text and link
(`sample-review.csv`): 21 rounds, 406 articles, 18 of them with a material error. The last round, seed 2121, has **0/20**. Each kind of error
was then searched for in the whole book, and the tests check that it stays away.

The samples alone would not have been enough. Systematic lists found what they had not shown: about 250 phrases that
had lost their label, 59 words without a row, 40 compounds with a typing error, 180 words with the wrong one of several
base words, and 190 feminine forms with a sense that only fits a man.

Links drawn at random were read once more. Of 180 before the last additions two were wrong, of 50 of the last 230 one.
The last sample of articles but one showed a kind that these had missed: a word that is spelled like a Sanskrit headword was
filed as a loan although Turner or Sen lists the Bengali word itself (*jāli* 'net', *dāl* 'lentils'). All words where this
is possible were read, and 15 more were corrected.

Edge cases checked: the first and last article, the pages without an article, articles across a page break, articles that DSAL
ran together, numbered homonyms, headings with several words, ~ for a stem that is pronounced otherwise, affixes, words in
two articles, and every article that only refers to another one.

## Limits

- The origins are Claude's work, and no person has checked them.
- A word without a link is not thereby a word without an origin. CDIAL lacks many Sanskrit words, and most compounds are
  only tied to one of their parts. Most loans from English have no link. 6,721 learned Sanskrit words have got one since, in the
  etymology sidecar ([review](../../../../../source_checklists/20270102-learned-words-review.md)).
- A few articles join two words, and the row then has the origin of one of them: *jamā* 391.8 (Turner's verb, and Arabic
  *jamʿ* 'total'), *kaṣā* 214.8 ('astringent', and 'to tighten' from Punjabi), *loṭā* 932.19 and *luṭā* 929.13 ('to plunder' and
  'to roll'), *halkā* 1048.18 (Arabic *ḥalqa* 'troop', and 'hot wave'), *āṭāśe* 106.5 ('twenty-eighth', and '(a child) born in the
  eighth month', which Turner has under 939).
- The Bengali text was compared with a machine reading of an older edition, not proofread letter by letter.
- `tests/test_biswas_2000.py` tests the parser on short articles in the book's style, because the pages are not in the repository.

## Commands

```bash
uv run python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz             # dry run
uv run python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz --install
uv run python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz --sample 7  # show 20 articles
uv run python -m pytest -q tests/test_biswas_2000.py
```

The importer reads `data/form-identities.csv` and needs the real file, not the Git LFS pointer.

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build and release will bring
up to date, and the appendices of the book.
