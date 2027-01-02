# Kittel, *Kannada-English Dictionary* (1894, revised edition 1968–1971)

Ferdinand Kittel, *Kittel's Kannada-English Dictionary*, revised and enlarged by M. Mariappa Bhat, 4 volumes
(Madras: University of Madras, 1968–1971; 1,781 pages). The first edition appeared in Mangalore in 1894. Citation key
`kittel1968`. DEDR cites the same edition as K.2, and the record `K2-Kannada` stands for that.

This is not the Kannada dictionary that Jambu already had: KEED (`uchida-rajapurohit2018`) is the *Kannada-English
Etymological Dictionary* by Uchida and Rajapurohit. About 17,600 of Kittel's words are in KEED too with the same
meaning, and about 39,400 have a spelling that no Kannada word of Jambu had.

## Source and scope

- **Text:** the digital edition of Digital Dictionaries of South Asia (DSAL, University of Chicago),
  <https://dsal.uchicago.edu/dictionaries/kittel/>, 1,781 pages copied on 31 December 2026. DSAL states that all rights
  are reserved; the text is used with permission via the SARVA project. The pages are not redistributed:
  `pages.tar.xz`, SHA-256 `463120173a917bbc4b2e798a8f208363d4de19f8bf5984ae948364a0d7588575`.
- **Print:** repairs were read from DSAL's images of the printed pages.
- **Included:** the whole dictionary, pages 1–1781, with its 63,439 entries and the compounds printed under them.
- **Excluded:** the prefaces, the table of transliteration and the list of abbreviations; the quotations from Kannada
  literature (which text is quoted for a word is kept, see [Texts](#texts)); proverbs and sentences.

`records.jsonl.gz` holds what the entries say, without the quotations. The rows can be built from it, so nobody needs the
pages for a rebuild.

## What the book marks, and how it is read

- **Type size.** Kittel prints native words in large type, and Sanskrit words, Tadbhavas (words that have changed their
  shape on the way from Sanskrit) and other foreign words in small type. DSAL's text has lost this. It was therefore read
  from the page images: the first line of each entry was found and paired with the entry, and the height of its letters
  measured. A small classifier, trained on the lines with a clear height, decided the others. The least certain ones were
  looked at, and 18 corrected. 18,500 entries are native and 44,939 are not (`layout.tsv.gz`).
- **Page and column.** `layout.tsv.gz` has the printed page and the column on which an entry begins. DSAL files an entry on
  the page on which it ends, so its page is higher for 646 entries.
- **"="** lists the forms of one word, but between learned Sanskrit words it often only joins synonyms. Two words that it
  joins are taken as one only if their sounds agree (`is_same_word` in `model.py`; `same.tsv` and `apart.tsv` hold 480
  pairs decided by hand). "= X, etc." points to the entry that has the full list, "= X No. 2" to a meaning of X.
- **Homonyms** are numbered separately in large and in small type, and the revised edition renumbered some of them without
  changing the references. A reference is resolved by number, type, meaning and by what the other entry points back to.
- **Square brackets and stars** are the additions of the revised edition. Its 1,262 new entries have the note "added in the
  revised edition". Its remarks ("@") are in the notes.
- **C.** means that a word is common to all Kannada people, "My." that it is used in Mysore, and so on. A region becomes a
  tag only if the word is limited to it (15,326 rows, nine in ten of them Mysore). Mangalore and the Bēḍas (fowlers) of
  Dharwar are new dialects in `cldf/dialects.csv`.

## Files

| file | what it does or holds |
|---|---|
| `import_source.py` | the command: builds the rows and writes everything below that is not made by hand |
| `extract.py`, `parse.py`, `markup.py`, `references.py` | the pages: entries, the pieces of an entry, DSAL's mark-up, the texts cited |
| `kannada.py` | the roman spelling of Kannada script, and how far two words are apart |
| `model.py` | the dictionary as a whole: references, meanings taken from other entries, links between the entries |
| `formation.py` | which words of the dictionary a word is made of |
| `rows.py` | the rows, the audit and the citations |
| `records.jsonl.gz` | the content of all entries as `extract.py` read it |
| `layout.tsv.gz` | printed page, column and type size of each entry, from the page images |
| `readings.json` | by hand: 1,960 entries and compounds that were read by eye; these fields replace the parser's |
| `headwords.tsv` | by hand: 146 headwords that DSAL typed, or the book printed, wrongly |
| `compounds.tsv` | by hand: 626 compounds with a wrong spelling or meaning, or that are no compounds |
| `slips.tsv` | by hand: 400 errors in the English: typing errors ("absencc"), and misprints that give another word ("a kind of anger" for an auger) |
| `same.tsv`, `apart.tsv`, `anchors.tsv` | by hand: words that are the same (269) or not (291), though "=" or their spelling joins or parts them, and words that hang on one entry or compound of several (356) |
| `members.tsv` | by hand: the entry behind the second member of a compound, 288 lines |
| `formed.tsv` | by hand: the word that an entry is formed from, or the two that it is made of, for 4,945 entries |
| `parts.tsv` | by hand: which entry a part of a divided headword stands for, 2,292 lines |
| `links.tsv` | the link of 20,511 words to another work, or to a set of Jambu's own, with the rule that gave it, and 97 refused by hand |
| `cited.tsv` | the page or number of each word of another dictionary that `links.tsv` leads to |
| `abbreviations.tsv` | the book's abbreviations: texts, glossaries, languages, regions |
| `audit.csv.gz` | a line for each entry, compound, spelling, form and reference, with what became of it |
| `citations.csv.gz` | which text the book cites for each row (like the audit, a .gz without compression, so that git can store a new version as its difference from the last) |
| `sample.csv`, `sample-review.csv`, `manifest.json` | the last seeded sample and the verdicts on it, the counts, and the checksum of the pages |

## Entries → audit → rows

| row | `Entry_Key` ends in | rows |
|---|---|---:|
| entry | `:e<n>` | 63,419 |
| compound printed under an entry | `:sub:<n>` | 23,751 |
| another spelling that has no entry | `:variant:<n>` | 1,853 |
| participle, plural or case that the book prints as a whole word | `:inflection:<n>` | 943 |
| form with a meaning of its own (`śīghraṁ` 'quickly' under `śīghra` 'quick') | `:form:<n>` | 259 |
| | | **90,225** |

Twenty entries give no row. Three are signs without a sound of their own (ೱ, ೲ and "ಙ್. ಂ"), and 17 only say where words with
a certain syllable are to be sought ("ಯಿ. for Kannaḍa words with this initial see ಇ"). 3,442 compounds are in the audit only:
2,669 have no meaning in the book, 503 are sentences, 170 have an entry of their own, and 100 were struck out by hand because
they are remarks or proverbs.

## Modelling

- `Entry_Key` is `kittel1968:p<DSAL page>:e<number on that page>`. `Source` gives the printed page and column,
  `kittel1968[p. 121, col. 2]`.
- `Form` is Kittel's roman spelling. Compounds have none in the book, and theirs comes from the script. `r̤` (ಱ) and `r`
  look alike before a consonant in the script, and there the roman headword decides.
- `Gloss` has the book's numbers, `(1) …; (2) …`. An entry that only says "= X" or "Tadbhava of X" takes the meaning of X,
  and one that repeats a part of what stands among the compounds of X ("anxiety, etc. see s. X") takes that in full. An entry
  that names nothing with a meaning takes that of the word that it is a spelling of (`adirisu`, which `adarisu` 'to make
  tremble' names). Kannada words inside a meaning are written in roman letters. 600 rows have no meaning, because the book
  gives none.
- `Etymology` has what the book says, in one order: the parts of a divided word, "Tadbhava of", "from", words after "=" that
  are not linked, the related words of other languages, and "cf.". A language without a word ("cf. Telugu") means that the
  same word is found there, and a word without a language ("cf. Telugu alugu, to be angry; alake, anger") is of the language
  before it. The book's languages are written out. Words after "=" that follow the meaning (in 608 entries and
  55 compounds) are mostly synonyms of its last sense, so they stay in `records.jsonl.gz` and are in no row.
- `Notes` says what a form is ("past participle of ī 1"), regions that hold for some meanings only, and the additions of the
  revised edition.
- `Tags`: `loanword` for small type, `loan:Sanskrit` for Tadbhavas and for words linked to a Sanskrit headword, unless they
  came through Marathi, Hindustani or another living language, `alternate`, `derived`, `compound`, `pp` and the other forms,
  affixes, `tr` and `intr`, `colloquial`, `proper-noun`, `reduplicated`. A word in small type that DEDR lists as Dravidian has
  no `loanword`; Kittel's own opinion stays in `Etymology` (`jōḷa` 'millet', "Tadbhava of yavanāla", stands under DEDR 2896).
- **Links inside the book.** A row has at most one link. Its own origin goes first. Otherwise it hangs on the word that it is
  a spelling, participle or form of (`Variant_Of_Key`), or on the words that it is made from (`Derivation_Parent_Keys`).
  Of the words that "=" joins, the one with an origin is the base.
- **Compounds** hang on their entry and on the entry of the second member. The second member changes its first letter after
  a vowel (`aḍagallu` 'a stone lying in the way' has `kallu` 'stone'), so it is looked up in both shapes. A spelling
  that belongs to several entries goes to the one that shares a meaning with the compound, and otherwise to the one named
  in `members.tsv`: `Compound` is empty for the usual entry of a member and names the compound for an exception.
- **`Link_Source`** says who made a link that the book does not state (25,343 rows). It was Claude Opus 5.6 each time, so the
  column ends in `claude-opus-5-6`. Before that stands the entry or word that `links.tsv` leads to: `CDIAL[2]`, `dedr[entry 332]`,
  `dbia[no. 3]`, or the place that `cited.tsv` gives (`molesworth1857[p. 2, entry 36]`). 4,691 words of `formed.tsv`, 141
  spellings of `anchors.tsv` and the 4 words that hang on a set of Jambu's own have Claude alone. What the book says itself
  leaves the column empty: "=", "see", "Tadbhava of", "fr.", the parts of a divided word, compounds under their entry,
  participles and plurals.
- **Learned words** without an origin of their own hang on the words that they are made of (24,156 loans, and 1,654 native
  entries in the same way). Most of them were formed in Sanskrit, so such a link says from which words of the book a word is
  made, and not in which language that was done.
  - Kittel divides 20,000 of them at a hyphen (`aṁśa-bhāga`). Each part leads to its entry. Where several entries are spelled
    like a part, it is the one with the number that the book prints, or the only loan among them, and otherwise the one that
    `parts.tsv` names, usually or for a single word: `kāla` is 'time' in `kālakṣēpa` 'spending the time', and 'black' in
    `kālamēṣi`, a plant. `akṣa` at the end of a word is mostly `akṣi` 'the eye' (`nalinākṣa` 'lotus-eyed'), not the entry
    `akṣa` 'a die for gambling'. A part without an entry is left out, and a prefix alone gives no link.
  - Others are formed from one entry by an ending or a stronger vowel, and the book does not divide them: `durjanate`
    'wickedness' from `durjana` 'a bad man', `dautya` 'the office of a messenger' from `dūta`. `formed.tsv` has the base of each.
    Where the book names it itself ("fr. ಕಥೆ"), that is taken.
  - Several formations of one Sanskrit root hang on the simplest noun of that root in the book (`bōdhaka` and `bōdhita` on
    `bōdha`). If it has no such noun, they stay without a link (`uktha`).

## Links to other works

Kittel says which words are Tadbhavas and names the Sanskrit word of most of them. Everything else in this section is
**Jambu's own work**, and the citation says `mixed`. `links.tsv` has the link of each word, its rule and the evidence. It was
worked out word by word against Jambu's tables of 31 December 2026 to 2 January 2027 and is installed as data, so a rebuild
does not change it.

| | rows |
|---|---:|
| under an entry of DEDR (`Parameter_ID` `d<n>`) | 6,887 |
| under an article of *Dravidian Borrowings from Indo-Aryan* or DEDR's appendix of loans (`dbia<n>`, `da<n>`) | 316 |
| borrowed from a headword of CDIAL (`Borrowed_From_Key` `id:<n>`) | 10,339 |
| borrowed from a word that CDIAL lacks (`id:loan-munda-<name>`, `id:loan-dbia-<n>`, `id:loan-dedr-<n>`, `id:e<n>`) | 196 |
| borrowed from a word of another dictionary (its `Entry_Key`, `keed2018:p181:c1:e16:donor:1`) | 2,769 |
| under a set of Jambu's own, or borrowed from one (`j<n>`, `id:j<n>`) | 4 |
| other spelling or form of another row | 16,716 |
| formed from other rows | 49,904 |
| none | 3,094 |

Through other rows, 15,836 of the 18,500 native entries (86%) and 43,212 of the 44,939 others (96%) reach an entry of DEDR,
DBIA or CDIAL or the record of another loan source. The build turns the words under `dbia` and `da` into loans of the
Indo-Aryan word behind the set.

**Dravidian (6,887 words).**

| rule | words |
|---|---:|
| DEDR lists the word with this spelling and meaning, and KEED prints the same number | 4,332 |
| DEDR lists it, and KEED has no number or another one | 1,696 |
| only KEED gives the number | 300 |
| by hand | 559 |

- What DEDR lists goes before Kittel's opinion and before a division into parts.
- DEDR writes `r` where Kittel has `r̤` before a consonant (`ārpu`, Kittel `ār̤pu`), so words were also compared without that
  difference.
- Where DEDR divides what is one entry here, the entry of the first meaning is taken.
- Most links by hand are words of which DEDR has another form: `kuṇuku` 'to play' stands under 1863, where DEDR has *koṇaku* 'to
  jump, leap'. Some 90 other native words, which DEDR does not list for Kannada at all, stand under the entry where it has the
  same word of Telugu, Tulu or another sister language.
- KEED prints a wrong number in some 30 places (782 `iṭṭi` as 780, 5320 `battu` 'to dry up' as 5520). A word that DEDR lists
  went by DEDR.

**Loans (13,307 words, without those under DBIA).** A loan is linked to the headword of CDIAL from which it ultimately comes,
whichever language passed it on, and otherwise to the oldest source word that Jambu has of it, or to the word of the living
language that Kannada took it from.

| rule | words |
|---|---:|
| the Sanskrit source that KEED prints for the word, and CDIAL has it with this meaning | 1,871 |
| the link of the same word in KEED ([its sidecar](../../etymologies/20260912-keed.csv)) | 1,169 |
| the same spelling and meaning as a headword of CDIAL | 2,446 |
| the same as a second headword that Turner names inside an article | 579 |
| the spelling of a headword that has no meaning in the table; its descendants have the meaning | 326 |
| a Tadbhava takes the link of the Sanskrit word that Kittel names | 1,532 |
| the Marathi or Hindustani word that Kittel names, and CDIAL has it | 390 |
| by hand | 2,026 |
| the word of Macdonell's Sanskrit dictionary with this spelling and meaning | 1,450 |
| a source word that CDIAL lacks, from the lists of such words in `data/other/params/` | 196 |
| the source word that KEED names for the same word | 496 |
| the source word that the Dictionary of Bhakti (73), Sen's Bengali dictionary (62) or a word list (3) names | 138 |
| by hand: the word of Molesworth's Marathi dictionary | 537 |
| by hand: the word of Platts's Urdu dictionary | 115 |
| by hand: a set of Jambu's own | 3 |
| by hand: the word of the Tamil Lexicon | 9 |
| by hand: the word of Steingass's Persian (9), McGregor's Hindi (7), Sheth's Prakrit (2), Tulpule and Feldhaus's Old Marathi (2) or Gwynn's Telugu dictionary (1), or of Sircar's glossary of inscriptions (3) | 24 |

- Endings differ in a regular way: Sanskrit *-ā* is Kannada `-e`, *-ī* is `-i`, and *-in*, *-r̥*, *-an* have their stem or their
  nominative. The meaning has to agree too.
- Verbs in `-isu` go to the Sanskrit verb where Turner has it, and otherwise to the noun. 74 nouns go to his verb, because he
  has no noun of it (`uñcha` 'gleaning').
- By hand: another stem or gender of the same word, an added *-ka* that does not change the meaning, homonyms, and words
  whose meaning the two books put differently. Agent nouns, abstract nouns, participles, gerundives and derivatives with
  vr̥ddhi are **not** linked to the simpler word that Turner has. They hang on that word in Kittel (see
  [Modelling](#modelling)).
- **Source words of other dictionaries** (634). KEED, the Dictionary of Bhakti and Sen's Bengali dictionary name the Persian,
  Arabic, Marathi, English or Portuguese source of many words, and these have rows of their own in Jambu. A word of Kittel
  that is the same word hangs on that row: `cādara` 'sheet' on Persian *chādar*. 284 are Persian, 207 Arabic. KEED's source goes
  before that of the others. Where KEED names only the source of a part, or a Sanskrit compound that Kittel divides, the parts
  in Kittel stay.
- **Words of Macdonell's Sanskrit dictionary** (1,450). A learned word that Turner does not list, because it lives on in no modern
  language, hangs on its row of Macdonell's *Sanskrit-English Dictionary* (1893), which is in Jambu too (`macdonell1893`): `adhvara`
  'a sacrifice'. Of several words with one spelling it is the one that has the meaning. 293 of these links were chosen by
  reading, because the two books word the meaning differently or spell the word in another way (`makura` 'mirror' on *mukura*).
- **Words of Molesworth's Marathi dictionary** (537). Kittel puts a Marathi word beside some 2,650 loans, mostly as
  Molesworth's *Marathi and English Dictionary* (1857) has it, and often in the same English words. That dictionary is in Jambu
  (`molesworth1857`). A loan for which neither Turner nor one of the sources above has a word hangs on its row there: `jājama` 'a
  floor-cloth' on *j̈āj̈am*. Where Turner has the Marathi word, the loan goes to his headword, as the other words that came
  through Marathi do. 77 of the 537 have no Marathi word beside them in Kittel, but agree with one of Molesworth's in form
  and meaning. Nine words hang on the Tamil Lexicon in the same way, among them two names of a caste of temple servants (`sātāni`).
- **Words of Platts's Urdu dictionary** (115). In the same way a Hindustani word that none of these sources explains leads to its
  row of Platts's *Dictionary of Urdu, Classical Hindi, and English* (1884), which is in Jambu too (`platts1884`): `kirāya` 'hire'
  on *kirāya*. 23 of the 115 have no Hindustani word beside them in Kittel.
- **Words of six other dictionaries** (24). Where Platts lacks a word, or has it in another meaning, a loan hangs on the row of
  Steingass's *Persian-English Dictionary* (9: `jarīpa` 'giraffe' on *zurāfa*) or of McGregor's *Oxford Hindi-English Dictionary*
  (7: `kayās` 'imagination, guess' on *qayās*). Two hang on a word of Sheth's Prakrit dictionary (`ēraṇiga` 'goldsmith' on
  *hēraṇṇia*), three on one of Sircar's *Indian Epigraphical Glossary* (`kṛidara` 'granary'), two on one of Tulpule and Feldhaus's
  *Dictionary of Old Marathi* (`vibāḍa` on *vibhāḍa* 'ruin; one who destroys'), and `cintāka` 'a kind of gold necklace' on Telugu
  *cintāku* 'tamarind leaf' in Gwynn's dictionary.
- **Source words that Jambu did not have** (28). 30 loans come from a word of English, Latin, Persian or Syriac that no source of
  Jambu had: `phalānili` 'flannel'. These source words are entries in
  [`20270101-kannada-loan-donors.csv`](../../../params/20270101-kannada-loan-donors.csv), each with the page of Kittel, of the Tamil
  Lexicon or of McGregor's Hindi dictionary that has it.
- **Words that came through a living language** (734, with those under DBIA). `Evidence` begins with that language and the word
  that Kannada took over: `aṭhara` '18' has "Marathi aṭharā, from aṣṭā́daśa". These rows have no `loan:Sanskrit`. A Marathi or
  Hindi word that is only derived from one of Turner's was accepted if he lists the derived form too, or if KEED has the link.
  Persian, Arabic, Portuguese and English words lead to the record that Jambu has of them in another loan source (`sipāyi`
  'soldier' to Hindi *sipāhī*). Kittel puts a word of a living language beside some 3,000 loans, and 2,920 of them lead to an
  older word or to one of that language. For the others these dictionaries have no word that fits.
- 97 words that look like an entry of another work and are none were refused by hand. They have a line without a target.
- The meanings of a homonym decide. Where a word has the meanings of two homonyms, it goes to the one of its first meaning. If
  KEED links the same word to another one whose meaning Kittel gives too, that link stays (`kuṣṭha` 'the plant Costus; leprosy'
  under 3371 'leprosy', `vara` under 11308).
- A Tadbhava does not take over a homonym that only its source word has: `karaga` 'water-jar' is under 2781 'water vessel',
  although its source `karaka` stands under 2782 'hail'.
- 333 rows are tagged `uncertain`, 234 of them with a link to another work: Kittel himself doubts the link ("perhaps", a
  question mark), or the link of the same word in KEED is unsure.

**Jambu's own sets.** Words that none of these works has, but that several languages share, get a set in
[`data/cognate-sets/`](../../../../cognate-sets/README.md). Its first file gives 12 words of Kittel their origin, such as
`rāhuṭi` 'a small tent' (j60). They have no link in this source's file and are counted below. Four more hang on a set in
`links.tsv`: `roḍḍa` 'the left side' (j75), `cari` 'small shot' (j15), `pattu` 'credit' (j56) and `dāvaḷi` 'a sort of woolen cloth'
(j22).

**Without a link (3,094 entries).** 1,347 are loans: Sanskrit words that neither Turner nor Macdonell lists (`ārālika` 'a cook'),
words of other languages for which Jambu has no source word, and words of which the book says nothing. 1,747 are native words
that DEDR does not have and that the book does not explain; many of them imitate a sound. A missing link is not a statement that
a word has no origin.

## Texts

`citations.csv.gz` (`Entry_Key`, `Siglum`, `Locator`) has 89,625 lines for 52,019 rows: which of 70 texts and glossaries the
book cites for a word, spelled as in its list of abbreviations, and where. `attestations.py` reads it and dates the words by
the texts in `data/texts/`. A reference behind a compound without a row counts for its headword. "My.", "Te." and other
labels of regions and languages are no texts. 13,008 lines have no place, because the book gives none.

## Repairs

DSAL's text is a careful copy, but about 2,700 places had to be repaired. They were found by comparing the Kannada headword
with the roman one, by the alphabetical order, by listing rare words and signs, by reading all entries of a kind, and in
the samples. Where the text itself was in doubt, the page image decided; the column `Basis` says it for each headword. Most
entries in `readings.json` needed no image: there the parser had misread the order of the pieces.

- **Headwords** (`headwords.tsv`, 146): 65 are mistyped or misprinted in Kannada script (ಪಕ್ಷರಾಜ for ಪಕ್ಷಿರಾಜ), and 28
  affixes have lost or gained their hyphen.
- **Lost signs:** a comma or semicolon after a Kannada word is missing in about 350 comparisons; a blank stands before ಱ or ೞ
  in 109 words; "of." is typed for "cf."; the tag for Kannada is left open over the English of some entries. The parser
  repairs these.
- **Errors in the English** (`slips.tsv`, 400). Most are words and names of plants that no other book has in this form
  ("absencc", "Adropogon"). Others give another real word, so no list of rare words shows them: `baramā` is 'a kind of auger' and not
  "a kind of anger", `puligil` 'the Indian beech' and not "leech". They came out when each meaning was compared, letter by letter and
  word by word, with the other meanings of the book and with those of the same word in the dictionaries that Jambu has. Of 30 that
  were looked up in the print, 26 are misprints of the edition of 1968 itself, two are DSAL's, and two are right as they stand.
- **Entries read by eye** (`readings.json`, 1,960): where the order of the pieces is unusual, where the numbers of the meanings
  are skipped or repeated, where a remark stands in a meaning, and where a list of related words is out of order.

## Transcription

`conversion/kittel-kannada.txt`. Every form tokenizes without `�`.

| Kittel | Jambu | |
|---|---|---|
| `kh`, `bh` … | kʰ, bʰ … | |
| `ṅ` | ŋ | |
| `ṛi` (ಋ) | r̩ | as in CDIAL's Sanskrit; the profiles of DEDR and KEED write ṛ, which is a flap elsewhere |
| `lṛi` (ಌ) | l̩ | |
| `ḥ` | ḣ | as in CDIAL's Sanskrit |
| `r̤` (ಱ) | ṟ | DEDR's `r̤` is another letter, ೞ |
| `l̤` (ೞ) | ṛ̆ | the retroflex approximant, as in the other Dravidian sources |
| `ṁ` | ṁ | the sign ಂ before y, r, l, v, ś, ṣ, s, h; before a stop Kittel writes the nasal |

Kittel's own letters stay in glosses, notes and etymologies.

## Seeded audit

Eight samples, 180 rows, were compared field by field with the images of the printed pages (`manifest.json`,
`seeded_samples`). The first four had 6 material errors in 80 rows, the next three 2 in 80. Each kind of error was repaired in
the whole book, and a new sample drawn. The last one (`sample.csv`, seed `kittel-kannada-r8`, verdicts in
`sample-review.csv`) has **0/20 material errors**.

Read besides: 34 links drawn at random (no error), pages 1 and 1781, entries that run over a page break, the headwords with
`r̤` before a consonant, entries with broken mark-up, all meanings with a rare word or sign, and all rows that a change of the
parser had altered. After the samples, the English words of every entry were compared with those of its rows. About 11,300
stood in no row, nearly all in remarks, sentences and the meanings of other languages' words. The gap was some 60 short
entries whose full meaning stands among another entry's compounds; they have it now. The same comparison of the shortest words
and signs, and one of the 16,523 numbered meanings, gave some 330 rows a lost part back: a botanist's name ("R. Br.", "D. C."),
small words in brackets ("(one)"), Kittel's "(?)", and to two entries (`aṇṇa`, `uṇ`) their second meaning.

The links of 1 January 2027, mostly of learned words, were checked apart from that. For each of the 10,012 different parts of
divided words, the entries of this spelling were compared with the meanings of the words that have it. Some 4,300 words with an
ending were read one by one beside the base that was proposed. Then 217 of the links were drawn at random and read. One was
wrong: `karmakṣama` 'competent to perform an act' hung on `kamra` 'desirous', because the book misprints its part *karma* so. A
list of the 67 words whose printed parts do not add up to the headword showed nine more parts that a misprint had led to a wrong
entry or to none. Two more lists showed wrong homonyms that no sample had met. One held the words that share no word of their
meaning with the entry of a part, but with another entry of the same spelling; eleven links were wrong: `viṣamuṣṭi`, a shrub of
the kind Strychnos, hung on `muṣṭi` 'fist' and not on `muṣṭi` 'the vomit nut'. The other held 1,200 entries whose meaning fits none
of the words that hang on them; 41 of these words hung on the wrong one: `ēkāha` 'the period of one day' on `aha` 'becoming' and
not on `ahan` 'a day'.

A second round added some 1,400 links. The 16,475 words that Kittel shares with Gwynn's Telugu dictionary had shown simple
formations that the first one had passed over, because it looked for a word of the meaning in common (`garvi` 'proud' from `garva`
'pride'). So the 2,900 loans without an origin were read once more, the words on which most others depend were sought inside
Turner's articles, and 1,100 loans were read beside Molesworth's Marathi dictionary. Each of these links was read twice, and then
185 of them, drawn at random, a third time. One was wrong: `śumbha`, the name of a demon and only then a word for a dull fellow,
hung on a Marathi word that has the second meaning alone. A list of all loans whose first meaning is not that of their Marathi
word showed one more, `hal` 'a consonant'. Both are without a link now.

The third round went through these lists of open words: the 546 that the book equates with another word, the 359 loans with the
spelling of a Sanskrit word whose verb or noun Turner has, the 450 beside which Kittel puts a word of Tamil, Telugu, Tulu or
Malayalam, the 622 that are spelled like a Kannada word with an origin but are explained in other words, the 966 that agree with a
word of another Dravidian language in sound and meaning, the 1,221 that have a second spelling (`hiḍalu` 'a broom', beside `hiḍlu`,
belongs to `hiḍi`), the 906 that begin like another word of the book or may be made of two and share a word of the meaning
(`toḷeyuvike` 'washing', from `toḷe` 'to wash'), the 1,558 that are another word with a known ending, those that the other two rounds
had left undecided, and the loans that Platts's Urdu dictionary or the list of source words of another dictionary may explain. It
gave some 1,140 links. `same.tsv`, `apart.tsv` and `anchors.tsv` decide of most equated words whether they are one word
(`jaragu` and `jara` 'gold') or only mean the same. The 1,670 pairs joined by "=" that are spelled least alike were read for this,
and some 25 more of them turned out to be synonyms (`roḍḍa` and `eḍa` 'left').

These links were checked in four ways. 180 of 1,145 new or changed ones, drawn at random, were read again, and none was wrong. The
comparison with the later links of Gwynn's Telugu dictionary brought ten more origins and showed a wrong one: `rājisu` 'to shine'
hung on `rāj` 'a king'. Of the 141 links to DEDR whose two meanings share only a general word, one was wrong: `siluku` 'balance in
hand' hung on 'to become entangled, fall into the hands of'. And the 306 open words for which the book prints no meaning were read
with their compounds, which gave some 40 origins (`altu`, a form of `al` 'to be not so-and-so'). The 561 entries without a meaning
were compared with the print, too: only `aṭōpu` had lost its own, 'control, power'.

The fourth round gave 191 open words an origin and 54 others a better one. The open words were compared once more with all words
of Jambu that have an origin, and with the 2.2 million rows of its other sources, also those without an origin, which explained
words such as `ēraṇiga` 'goldsmith'. Then the words that may hang on the wrong one of two words of the same spelling were read: 583
pairs of spellings and 345 compounds. Some 10 groups and 17 compounds were wrong. `harisu` 'to make run', of `hari` 'to run', had
stood under `arisu` 'to have cut off', and the participle `kāva` 'guarding' had the meaning of `kāba` 'seeing'. Last, the meanings
were compared with each other and with those of other dictionaries, which corrected 146 of them (see [Repairs](#repairs)).
394 rows changed and two are gone, and all of these were read.

The fifth round came when Macdonell's Sanskrit dictionary was in Jambu: 1,440 open loans hang on his words now. The other open
words were read once more, one by one, and so were the 279 whose origin the book names at another spelling only (Marathi *khājẽ* at
`kajjāya`, nothing at `kajja`). 188 of them have an origin now, 38 of these as words formed from another word of the book
(`hoṭṭega` 'a corpulent man' from `hoṭṭe` 'belly'). The loans of the earlier rounds were compared with Macdonell's words of the same
spelling as well. 13 of them lead to another word now, most of them because the first of their meanings belongs to it: `kaliṅga`
is the name of a country before it is a shrike.

Four more kinds of error showed only in lists of all rows of one shape:

- **Homonyms.** Some 1,900 words were read whose meaning differs from the first meaning of the word that they hang on. About 110
  hung on the wrong one of two words that are spelled alike: because Turner has several entries for the Sanskrit word that Kittel
  names (`karaga`, above), or because a reference in the book has an outdated number (`kēru` 'wall' on `kēr` 'marking-nut tree').
- **Remarks as meanings.** In lists of the meanings that consist of function words, end in the middle, begin with a mark or speak
  of the word itself, some 30 held only a remark ("common Tadbhava of X" had given 'common') or had lost a word.
- **Comparisons cut short.** A related word whose language is not repeated was missing in some 700 rows, and so were the "cf."
  behind a compound and the related words of 30 compounds that are also entries. All the rows that changed were read. Of the
  11,432 places where the book names a language and a word of it, 113 are still in no row: they belong to compounds without a
  meaning, or to remarks.
- **Entries that only name another.** 70 of them had no meaning, among them `mana` 'mind' and `miga` 'wild beast'. Those that had
  taken only a part of the other word's meanings were read, and six had the wrong part (`accari` 'wonder' had 'a man who
  wonders', `āse` 'desire' only 'a region').

## Limits

- The links are the work of Claude Opus 5.6, and no person has checked them.
- The type size is read by program. A wrong one makes a native word look like a loan, or the reverse; the check of the least
  certain lines found 18 in 63,439.
- 600 rows have no meaning. Many are names of plants that the book explains only in Kannada.
- The Kannada quotations were not read, so what they show about a word is lost.
- The spellings that KEED and Kittel share are not merged. A word that both books have is in Jambu twice, as with other
  dictionaries of one language.

## Commands

```bash
uv run python data/other/forms/raw_data/kittel_kannada_1968/import_source.py                       # dry run
uv run python data/other/forms/raw_data/kittel_kannada_1968/import_source.py --install
uv run python data/other/forms/raw_data/kittel_kannada_1968/import_source.py --pages pages.tar.xz  # read the pages again
uv run python -m pytest -q tests/test_kittel_1968.py
```

Deferred: the compiled tables in `cldf/` and the browser database, which the next full build will bring up to date.
