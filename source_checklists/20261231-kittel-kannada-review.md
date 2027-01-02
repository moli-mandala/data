# Kittel's Kannada dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/kittel_kannada_1968/README.md); this is the review.

| | |
|---|---|
| Source | F. Kittel, *Kannada-English Dictionary*, revised and enlarged by M. Mariappa Bhat, 4 volumes, Madras 1968–1971; the digital edition of the Digital South Asia Library (DSAL), 1,781 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `kittel1968` |
| Installed | `data/other/forms/20261231-kittel-kannada.csv` (90,225 rows) and `.yaml`, `append_order` 126; 28 source words in `data/other/params/20270101-kannada-loan-donors.csv` |
| Package | `data/other/forms/raw_data/kittel_kannada_1968/` |
| Profile | `conversion/kittel-kannada.txt`, new |
| Tests | `tests/test_kittel_1968.py` |

Jambu's other Kannada dictionary, KEED (`uchida-rajapurohit2018`), is another book. Kittel's is the older and larger one:
63,439 entries, of which about 17,600 are in KEED too with the same meaning. About 39,400 have a spelling that no Kannada
word of Jambu had.

## From entries to rows

| rows | |
|---|---:|
| entries | 63,419 |
| compounds printed under an entry | 23,751 |
| other spellings that have no entry | 1,853 |
| participles, plurals and cases that the book prints as whole words | 943 |
| forms with a meaning of their own | 259 |

Twenty entries give no row: three are signs without a sound of their own, and 17 only say where words with a certain syllable
are to be sought. 3,442 compounds are in the audit only, because they have no meaning in the book, are sentences, or have an
entry of their own.

| links | rows |
|---|---:|
| under an entry of DEDR | 6,887 |
| under a loan set of DBIA or of DEDR's appendix | 316 |
| borrowed from a headword of CDIAL | 10,339 |
| borrowed from a word that CDIAL lacks | 196 |
| borrowed from a word of another dictionary | 2,769 |
| under a set of Jambu's own, or borrowed from one | 4 |
| other spelling or form of another row | 16,716 |
| formed from other rows | 49,904 |
| none | 3,094 |

## Decisions to review

- **The size of the type decides what is a loan.** Kittel prints native words in large type, and Sanskrit words, Tadbhavas
  and other foreign words in small type. DSAL's text has lost this. A program read it from the page images: 18,500 entries
  are native and 44,939 are not. Small type gives the tag `loanword`, whether or not a source is known.
- **DEDR before Kittel.** Kittel wrote long before Burrow and Emeneau, so all links are Jambu's own work. What DEDR lists goes
  before his opinion: `jōḷa` 'millet' stands under DEDR 2896 although he calls it a Tadbhava of *yavanāla*. His opinion stays in
  `Etymology`, and such words have no `loanword`.
- **One link in each row.** A word's own origin goes first. Otherwise it hangs on the word that it is a spelling or form of, or
  on the words that it is made from. So 86% of the native entries reach an older word, and 96% of the others.
- **Learned compounds hang on their parts.** Kittel divides some 20,000 learned words at a hyphen (`kāla-kṣēpa` 'spending the
  time'), and 4,900 more are formed from another entry by an ending or a stronger vowel (`durjanate` 'wickedness' from
  `durjana` 'a bad man'). Most were made in Sanskrit and borrowed ready-made. The link says from which words of the book they are
  made, and not in which language that was done; `loanword` stays. Many parts are spelled like several entries. Which one is
  meant was decided by the meaning and stands in `parts.tsv` and `formed.tsv`.
- **Learned words that Turner lacks** hang on their row of Macdonell's Sanskrit dictionary (1893), which is in Jambu since 2027:
  1,450 loans, such as `adhvara` 'a sacrifice'. Of several words with one spelling it is the one that has the meaning.
- **Source words that other dictionaries name.** 634 loans that Turner does not explain hang on a source word that Jambu has from
  KEED (496), the Dictionary of Bhakti (73), Sen's Bengali dictionary (62) or a word list (3): `cādara` 'sheet' on Persian
  *chādar*. Most are Persian and Arabic.
- **Marathi words.** Some 2,650 loans have a Marathi word beside them in Kittel, mostly as Molesworth has it. 537 loans for
  which neither Turner nor the sources above have a word hang on the row of Molesworth's dictionary in Jambu: `jājama` 'a
  floor-cloth' on *j̈āj̈am*. In 77 of them Kittel names no Marathi word, and the link rests on form and meaning alone.
- **Hindustani words.** 115 loans hang on the row of Platts's Urdu dictionary in Jambu in the same way: `kirāya` 'hire' on *kirāya*.
  In 23 of them Kittel names no Hindustani word.
- **Words of six other dictionaries.** 24 loans hang on Steingass's Persian (9), McGregor's Hindi (7), Sheth's Prakrit (2),
  Tulpule and Feldhaus's Old Marathi (2) or Gwynn's Telugu dictionary (1) or on Sircar's glossary of inscriptions (3), because
  none of the works above has the word:
  `ēraṇiga` 'goldsmith' on Prakrit *hēraṇṇia*.
- **Jambu's own sets.** Words that none of these works has, but that several languages share, get a set in `data/cognate-sets/`.
  12 words of Kittel have their origin in its first file, such as `rāhuṭi` 'a small tent', and four hang on such a set in
  `links.tsv`. Three more words of that file have their origin here and will leave it: `pacārisu` 'to reproach' and `jaṇṭisu` 'to
  join' follow their base words, and `jañjaḍa` 'trouble' belongs to Turner's entry 5085.
- **"=" does not always mean the same word.** Between learned Sanskrit words it often only joins synonyms. Two words that it
  joins are taken as one if their sounds agree; 560 pairs were decided by hand.
- **Loans go to Turner's headword,** whichever language passed them on, as in data PR 49. Verbs in `-isu` go to the Sanskrit
  verb where he has it. Agent nouns, abstract nouns, participles, gerundives and derivatives with vr̥ddhi are not linked to the
  simpler word that he has instead, but hang on that word in Kittel.
- **Words that came through Marathi or Hindustani** go to Turner's headword too, if he has the word that Kittel names:
  `aṭhara` '18', from Marathi *aṭharā*, is under 946 *aṣṭā́daśa*. Persian, Arabic and English words lead to the record that Jambu
  has of them in another loan source, such as Hindi *sipāhī* for `sipāyi` 'soldier'. Such rows have no `loan:Sanskrit`, and the
  column `Evidence` of `links.tsv` begins with the word that Kannada took over. 528 links were added on 2027-01-01 in this way
  and by reading once more the words that had none.
- **Homonyms go by their meaning.** Turner has several entries for many Sanskrit words, so a Tadbhava does not always take the
  link of the word that Kittel names: `karaga` 'water-jar' is under 2781 'water vessel', its source `karaka` under 2782 'hail'.
  A word with the meanings of two homonyms goes to the one of its first meaning, unless KEED's link to the other one fits too.
- **KEED's wrong numbers.** Some 30 DEDR numbers that KEED prints belong to another entry (780 for `iṭṭi`, which is 782). Kittel's
  words stand under the right one. KEED's own rows are left as they are.
- **Two rows for one word.** Words that both dictionaries have stay in Jambu twice, once from each book, as with other
  dictionaries of one language.
- **Compounds are rows,** and hang on both of their members. The book gives them in Kannada script only, so their roman spelling
  is made from the script by Kittel's rules.
- **Meanings from another entry.** An entry that only says "= X" or "Tadbhava of X" takes the meaning of X. One that only repeats
  a part of what stands among the compounds of X ("anxiety, etc. see s. X") takes that in full. One that names nothing with a
  meaning takes that of the word that it is a spelling of.
- **Regions.** "My." (Mysore) and the like become a dialect tag only if the word is limited to the region. Where it holds for
  one of several meanings, it is in `Notes`.
- **Quotations are left out,** with proverbs and sentences. Which text is cited for a word, and where, is in `citations.csv.gz`:
  89,625 references to 70 texts and glossaries, all of them in `data/texts/`.
- **Transcription.** Kittel's `r̤` is the letter ಱ and becomes ṟ, his `l̤` is ೞ and becomes ṛ̆. DEDR's `r̤` is the letter ೞ. The vowel
  `ṛi` becomes r̩, as in CDIAL's Sanskrit.
- **Repairs.** About 2,700 places were corrected by hand or by rule: 146 headwords, 400 errors in the English, 1,960
  entries and compounds read by eye, and lost signs that the parser puts back. Where DSAL's text was in doubt, the page image
  decided.

## A gap in the build script

`unify_cldf.py` accepted a numbered section of a CDIAL entry as the source of a loan (`id:13574-2`), but not if the entry's
number has a letter (`id:7799q-2`), and dropped such a link without an error. It accepts both now. Two of the new words need it:
`parājita` 'defeated' and `sambādha` 'narrow'.

## Languages and dialects

No new language. Two dialects are new in `cldf/dialects.csv`: Mangalore (33 rows) and the Bēḍas, a community of fowlers near
Dharwar (66 rows). The point for the Bēḍas is the town of Dharwar. Mysore (14,146) and the Southern Maratha country (1,235)
were there already from KEED.

## Quality

- Eight random samples, 180 rows, were compared field by field with the images of the printed pages. The first seven had eight
  material errors. Each kind of error was repaired in the whole book. The last sample has 0/20 (`sample-review.csv`).
- 34 links to other works drawn at random were read again, without an error, and later 60 links to source words of other
  dictionaries, without an error either.
- Of 157 links between the entries drawn at random, one was wrong: `karmakṣama` hung on `kamra` 'desirous', because the book
  misprints its part *karma* so. A list of the words whose printed parts do not add up to the headword showed nine more parts that
  a misprint had led to a wrong entry or to none. Then all words were listed that share no word of their meaning with the entry of
  a part, but with another entry of the same spelling: eleven links were wrong, such as that of `viṣamuṣṭi`, a shrub of the kind
  Strychnos, to `muṣṭi` 'fist' in place of `muṣṭi` 'the vomit nut'. Last, 1,200 entries were read whose meaning fits none of the
  words that hang on them: 41 of these words hung on the wrong one, such as `ēkāha` 'the period of one day' on `aha` 'becoming' in
  place of `ahan` 'a day'. All are repaired.
- Of the some 1,400 links of the second round, each read twice before, 185 were drawn at random and read again. One was wrong,
  `śumbha` on a Marathi word that has only its second meaning, and a list of such cases showed one more. Both links are gone.
- The third round (some 1,140 links) looked for what the first two had passed over: open words that the book equates with another
  word or compares with Tamil, Telugu, Tulu or Malayalam, open words that agree with a word of another Dravidian language, open words
  spelled like a Kannada word with an origin, open words that are another word with an ending, and loans that Platts's Urdu dictionary
  explains. Each proposal was looked up in the book itself, and where it leads to another work in DEDR, Turner, KEED, Molesworth,
  Platts or the Tamil Lexicon, before it was entered.
- Of the 1,145 links that were new or other than before in the third round, 180 were drawn at random and read again, and none was
  wrong. Two lists found two wrong ones, which are repaired: the differences from the links of Gwynn's Telugu dictionary (data PR
  136) showed `rājisu` 'to shine' under `rāj` 'a king', and the 141 links to DEDR that share only a general word of the meaning
  showed `siluku` 'balance in hand' under 'to become entangled, fall into the hands of'.
- All 561 entries without a meaning were compared with the printed article. One had lost it, `aṭōpu` 'control, power', because the
  article repeats its headword before the meaning; `readings.json` has it now.
- The fourth round compared the open words with all words of Jambu that have an origin, and with the rows of all its sources, also
  those without an origin. 191 open words have an origin now. Each link was looked up in both books.
- 583 pairs of words with one spelling and 345 compounds were read, because their links were the least certain. Some 10 groups and 17
  compounds hung on the wrong word, such as `harisu` 'to make run' on `arisu` 'to have cut off'. They are repaired.
- Every meaning was compared with the other meanings of the book and with those of the same word in other dictionaries, to find words
  that differ in a letter or two. 92 errors came out that all samples had passed. Some give another real word, such as "a kind of
  anger" for an auger. Of 30 that were looked up in the print, 26 are misprints of the edition of 1968 itself.
- 394 rows changed in the fourth round and two are gone; all of these were read.
- In the fifth round all words that were still open were read once more, and looked up where a source seemed possible. 1,440 loans
  hang on words of Macdonell's Sanskrit dictionary now, and 188 other words have an origin. 1,708 rows changed in this round; the
  268 without Macdonell were all read, and his links were read in lists with the meanings of both books side by side.
- The English words of every entry were compared with those of its rows, and so were all 16,523 numbered meanings. Some 60 short
  entries got the full meaning that stands elsewhere in the book, and some 330 rows a small lost part, such as "R. Br." or "(one)".
- Some 1,900 words whose meaning differs from the first meaning of the word that they hang on were read. About 110 hung on the
  wrong one of two words that are spelled alike (`kēru` 'wall' on `kēr` 'marking-nut tree') and were moved.
- The book often names a language once for several words ("Te. ಅಲುಗು, to be angry; ಅಲಕೆ, anger"). The words after the first were
  missing in some 700 rows and have been added. All of these rows were read.
- Of the entries that only name another word of the book, 70 had no meaning and have one now (`mana` 'mind'), and six had taken
  the wrong part of the other word's meanings (`accari` 'wonder' had 'a man who wonders').
- Lists of meanings that consist of function words, end in the middle or begin with a mark showed some 30 that held only a remark
  of the book ('common' from "common Tadbhava of X") or had lost a word. They were repaired.
- The importer refuses a decision or a correction whose word or text it does not find.
- No person has checked the links, and the type size is read by program: a wrong one makes a native word look like a loan, or
  the reverse. The check of the least certain lines found 18 of them.

## Meanings of older words

`concepts.py` links a meaning to Concepticon by its English words, and decides an ambiguous one ('fat', 'wood') by similar
words of all sources, so a large dictionary also moves older words. In the first trial build 146 of them moved, and 18 words
for 'fat', such as Ashkun *śikā́*, went from the substance to 'obese'. Nine clue words more in the hand-edited
`gloss_homonyms.tsv` (for 'fat', 'wood' and 'second') repair that, and also some 55 words for 'fat' that were wrong before,
such as Gondi *koṛvinj*. In the final build 191 older words change, most of them for the better: "A dog" and "A surname"
had no meaning until now. Some 20 change for the worse, among them four words for 'wind' that look like Kannada `muri` 'to
wind' (Tagin *duri*).

The links added on 2027-01-01 would have moved four older words for 'leave, holiday', such as Hindi *chuṭṭī*, to the verb 'to
leave'. Four clue words more for 'leave' prevent that. They also take the verb away from Tamil *viṭai* 'leave, permission',
Malayalam *viṭuti* and Marathi *mokḷīk*, which had it wrongly.

## Build and tests

All stages of `make all` were run on main at `8731951d` with and without the first version of this source (90,243 rows), and the
tables compared row by row.

- **Words and links.** `forms.csv` grows from 1,686,233 to 1,776,476 rows and `edges.csv` from 904,966 to 982,372. All 90,243
  new words and 77,406 new links are this source's, and no word, link or address of another source changes. Each of the
  57,991 references in the source file arrives. Kannada grows from 57,223 to 147,466 words.
- **Dates.** 49,029 of the new words get a year from the texts that the book cites for them.
- **Meanings.** 33,116 of the new words are linked to a concept.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **Sizes.** `form-source-keys.csv` grows from 73.1 to 77.9 MB and `form-id-aliases.csv` from 71.0 to 75.1 MB. They are not in
  Git LFS, and GitHub refuses a file above 100 MB.
- **With the newest main** (`16e31007`, which has the corrected words of Turner's CDIAL and the loans in the Munda lists) the
  corrected version was built as far as the alignments. All its rows and links arrive there too. The tables have 1,887,597 words,
  and the two files come to 84.5 and 80.4 MB.

- **The links of 2027-01-01** were built as far as the concepts on main at `0b444344`, in a state that lacked only the last 41
  corrections named above. Against the tables of main, two rows are new, one is gone and 25,797 are changed, all of them this
  source's. `edges.csv` grows from 1,116,448 to 1,161,182. All links arrive, and no word, link or address of another source
  changes. Five words of other sources get another concept: three words for 'leave, permission' (Tamil `viṭai`) rightly lose the
  verb LEAVE, Marathi `brāhmaṇya` loses STATE, and Braj `kamāna` gains BOW.
- **The links of 2027-01-02** and their `Link_Source` were built as far as the concepts on main at `72fd4998` with Jambu's own sets
  (data PR 127), once with and once without them, in a state that lacked only the last 64 changed rows. 2,588 rows change, all
  of them this source's. Four spellings are gone, because they have an entry of their own, and the source words that Jambu did not
  have are new. Of the 124,676 links in the source file 124,170 arrive as they stand, 302 as loans through their set of DBIA or of
  DEDR's appendix, and 204 under the newer address of their word. So do all 23,473 names in `Link_Source`. No word, link or address
  of another source changes. One word of another source gets another concept: Braj `nibahatu` 'to practise; bear (the hardship of
  yoga)' goes from CARRY to ENDURE.
- **The fourth round** went through all ten steps that make the tables, on main at `75aef947`, once with and once without it.
  357 rows change and two are gone, all of them this source's. `edges.csv` has 248 links that are new and lacks 60 old ones. Of the
  124,920 links in the source file 124,408 arrive as they stand, 304 as loans through their set of DBIA or of DEDR's appendix, and
  208 under the newer address of their word. So do all 23,721 names in `Link_Source`. No word, link, address or concept of another
  source changes.
- **The fifth round** went through all ten steps too, on main at `6b4120dc` with Macdonell's dictionary (data PR 163).
  Compared with the same build without this round 1,695 rows change, all of them this source's. `edges.csv` has 1,650 links
  that are new and lacks 17 old ones. Of the 126,553 links in the source file 126,041 arrive as they stand, 304 as loans
  through their set of DBIA or of DEDR's appendix, and 208 under the newer address of their word. So do all 25,343 names in
  `Link_Source`. No word, link or address of another source changes. Seven words of other sources get another concept,
  because the English word is ambiguous and is decided by related words: Hindi `ni-`, `ni` and `nī` go from BACK to BACK
  (DIRECTION), which is right; Tamil `taṭi` from BOW to GREET, which is not; Sindhi `kamu` from one INTEREST to the other,
  and Marathi `udgam` and Parachi `rhaɣam` 'spring' from SPRINGTIME to JUMP.

The first version passed the whole test suite: 4,773 tests on the committed tables and 4,780 on the rebuilt ones with main at
`8731951d`, and 5,135 on the committed tables with main at `0b157cf3`. Some 30 to 40 tests are skipped, because they need a
book that the repository does not have. On the tables of the last trial build 5,699 tests pass and two fail. One of these
wants the alignments of Indo-Aryan words, which `derive.py` makes and the trial left out. The other wants a new copy of this
source's checklist, because its documents had changed after the build; the copy is made. `make check-sources` passes, and
`profile_policy.py check` reports no violation. With the links of 2027-01-02, the tests of this source and those on links,
sets, checklists and tables pass on the committed tables. On the tables of the trial build two of these fail, neither through
this source: the note of a Prakrit word in Jambu's own sets names an older spelling, which data PR 140 corrects, and the
trial did not run `make_refs.py`. The fourth round was tested with the whole suite on rebuilt tables, with main at
`75aef947`: 7,453 tests pass, 30 are skipped and five fail. The same five fail on tables that were rebuilt from main without
this round. They are about 88 checklists that a build makes stale, the counts of Burushaski and of Kalasha links, one cell of
the alternates with a slash, and the size of `cldf/edges.csv`, which data PR 154 stores in pieces. The fifth round was tested
with the whole suite on rebuilt tables too, with main at `6b4120dc` and Macdonell's dictionary: 7,689 tests pass, 30 are
skipped and five fail. Four of them fail in the same way on tables that were built without this round: words of other sources
have changed on main since the last rebuild (Burushaski, Kalasha and Biddulph's Kati), and every build makes the checklists
of its own documents stale. The fifth asks whether Git has the pieces of the new tables, and passes as soon as they are
added.

## Not done here

- The compiled tables in `cldf/` are left to the next rebuild. Since data PR 113 they hold this source without the links of
  2027-01-01 and 2027-01-02.
- The browser database was not refreshed (gate 13); that belongs to the rebuild too.
- Some 80 loans beside which Kittel puts a word of Marathi, Hindustani or another living language lead to no other word,
  because none was found for them in Turner or the dictionaries that Jambu has. The same holds for some 1,300 other
  loans, mostly Sanskrit words that neither Turner nor Macdonell lists, and for 1,747 native words that DEDR does not have.
