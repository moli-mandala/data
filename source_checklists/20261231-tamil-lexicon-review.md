# The *Tamil Lexicon* (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and etymological sources. The
[package README](../data/other/forms/raw_data/tamil_lexicon_1936/README.md) explains the files and how an article is read;
this is the review.

| | |
|---|---|
| Source | *Tamil Lexicon*, published under the authority of the University of Madras, six volumes, 1924–1936, 3,928 pages, and a Supplement, 1938–1939, 423 pages; the digital edition of Digital Dictionaries of South Asia (DSAL), copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies, the Tamil definitions and the quotations are not redistributed |
| Citation key | `madras-tamil-lexicon`, which two words of the Muduga list already cited |
| Installed | `data/other/forms/20261231-tamil-lexicon.csv` (117,480 rows) and `.yaml`, `append_order` 131; `data/other/entry_texts/20261231-tamil-lexicon.csv` (284 literal meanings) |
| Package | `data/other/forms/raw_data/tamil_lexicon_1936/` |
| Profile | `conversion/dedr.txt`, which was there: DEDR writes Tamil as the *Lexicon* does |
| Tests | `tests/test_tamil_lexicon_1936.py` |

All rows are Tamil (`Tamil`), of which Jambu had 14,457 words, 11,977 of them from DEDR. 16 dialects are new, no language and
no tag.

## From articles to rows

DSAL's text has 117,804 articles. Every article is one row, except 318 on letters and syllables and 6 on signs for numbers,
which are in the audit only.

| rows | |
|---|---:|
| under an entry of DEDR | 10,967 |
| borrowed, linked to CDIAL | 7,692 |
| borrowed, without a link | 16,192 |
| variant of another article | 3,975 |
| derived from another article | 16,006 |
| compound of other articles | 46,248 |
| without a link | 16,400 |
| all | 117,480 |

23,914 rows are tagged as loanwords: Sanskrit 20,094, Urdu 1,439, Arabic 350, Telugu 288, English 283, Prakrit 164,
Hindustani 155, Persian 116, Marathi 80, Portuguese 53, Kannada 36, French 35, Malay 24, Malayalam 20, Pali 14, Sinhalese 11,
thirteen others under 10. For 704 the book has only the asterisk with which it marks words of foreign origin up to page 506.
4,705 rows have a dialect, 2,059 of them Jaffna, 760 Nāñcil-nāṭu and 632 Pondicherry.

## Decisions to review

- **The words of DEDR are recognised by form and meaning.** DEDR cites no pages, but it took most of its Tamil words and their
  meanings from this book. Where two entries fit, the first meaning of the article decides; the audit names the others. 504 cases
  were read and decided by hand (`dedr.csv`, 72 of them against an entry that seemed to fit). A word that the *Lexicon*
  derives from Sanskrit and DEDR lists as Dravidian stands under DEDR's entry, and `Etymology` keeps what the *Lexicon* says.
- **A loan is what the *Lexicon* derives as a whole from a foreign word.** For a compound of a Sanskrit word that is also a word
  of its own in Tamil (*āttiyantam* 'beginning and end'), the parts are the better link; it is not tagged as a loan.
- **The Sanskrit words of loans are linked to CDIAL** where the form and the meaning fit. CDIAL prints many Sanskrit words only
  inside an entry; 384 loans were found there. 2,127 links whose meanings share no word were read one by one. Where
  CDIAL has two words spelled alike, the meaning does not always show which one is meant: *maṇi* 'gem' stood under 9732
  'hump of camel' and not under 9731 'jewel'. A comparison with the loans of Gwynn's Telugu dictionary showed 38 of these. Then
  the loans of all 519 headwords that have such a double were looked through, 123 loans that fit a neighbouring entry better and
  172 that lead to a plant, an animal or a place without naming one, which gave 27 more (*cuntari* 'beautiful woman' stood under
  the tree *sundarī*). 57 of the 65 lead to another entry now, and 8 have no link, because CDIAL lacks the word that is meant.
  383 loans in all are decided by hand (`loans.csv`).
- **Nothing that the book hedges is linked.** 11,204 articles have an origin with *prob.*, *perh.* or *cf.*, or a reference that
  fits several words or none; the audit lists them with the words considered (`left_open`).
- **"See X" is often a synonym.** It makes a word a variant only if X is spelled nearly alike. The meaning of X is taken over in
  both cases, and `Notes` names X.
- **The parts of compounds** are the weakest links, because the book seldom says which homonym it means. See "Quality".
- **Supplement.** Its articles are rows of their own. It numbers homonyms anew and does not refer to the main work.
- **The Tamil definitions are left out.** The checklist wants every field that the source has, but they are most of DSAL's text,
  which may not be passed on in another form. Some places give the meaning only there; three glosses were translated from them
  (`editorial.csv`).
- **Districts and communities as dialects.** The points are those of the town that the district is named after. The speech of
  Brahmins, Muslims, Paravar and Kāṭar has no point. `Loc.` names no place and is the tag `dialectal`.
- **Misprints of the book** are corrected where the headword's two spellings, the alphabetical order or the Tamil definition show
  them; `corrections.csv` and `headwords.csv` do not tell them from DSAL's, since volumes I.2–3, III.1, III.3–5 and V have no
  scan. Old spellings of the English stay.

## How the text was checked

- **Completeness.** Every page from 1 to 3928 and of the Supplement has its articles. The prefaces count 104,405 and 13,357
  words, DSAL has 104,614 and 13,190. The parts that differ most (III.5, VI.2 and the Supplement) were compared with the scans on
  twelve pages, headword by headword: none is missing, so the book's own counts are off.
- **Headwords.** The Tamil and the roman spelling were compared in all 117,804 articles. 1,282 disagree. In 742 cases other
  words of the book with the same part settle it, in 295 the alphabetical order, in 17 the scan; the others were read. Now all
  agree.
- **Homonym numbers.** DSAL types ¹⁰ as ¹ and lost others; 53 are restored from the order of the articles.
- **Tamil words inside the English.** All 15,980 were compared with the headwords; 150 were typing slips, such as *ottōḻicai* for
  *ottāḻicai*. Some look odd and are printed so; see below.
- **English.** Words that occur once were read as a list, and all glosses were searched for lost brackets, stray figures and
  broken ends. About 500 slips are corrected, and where a number or a passage was lost, the Tamil definition or the scan gave it.
- **Origins.** Sanskrit words divided at the end of a line (917) are joined, with or without the book's own hyphen.
- **Cited texts.** The thread that dates words by their texts read the citations on its own. The two readings agree on 90,142
  citations; the differences were settled one by one.

## Single entries

So that nobody "corrects" them back (page.entry of DSAL):

- **Printed so,** though another spelling is usual: *muka-v-apiṉayam* (78.22 and ten more), *nañcey* (2794.8, 2794.12, 2795.1),
  *vaiyiṭūriyam* (3271.15), *taṉṉakaram* (3859.17), *teṅkalai* (3883.18), *pāveṭṭai* (4050.6), *pitir-t-turōkam* (1986.6);
  *ishtĕhār* (372.30); *Śiva* (4015.7), *Gaṇēśa* (207.9) and *Śrīraṅgam* (160.24) beside the usual *Šiva*, *Gaṇēša*; *Upanisad*
  (105.2, 889.1, 3368.14, 3927.30); the signs for beats "1 ƨ 0" (1984.18).
- **"id." after *maṇṭitam*** (4310.3 *maṇṭila-v-araṅkam* 'circus tent') is printed, but means *maṇḍala*. The row is linked to
  *maṇṭilam*; `Etymology` says what the book says.
- **No meaning:** 862.9 and 2161.27 refer to words that the book does not have.

## Quality

- **Samples.** Four random samples were compared with DSAL's text and, where there is a scan, with the print: 40 articles without
  an error; 60 with two mistyped Tamil words inside a meaning (1462.6, 1996.1) and one loan linked to the wrong Sanskrit word
  (1386.10); 20 with one compound on the wrong one of two homonyms (4148.9); and, after all these classes were searched and
  corrected, a fresh 20 without an error, 16 of them compared with the scans (`sample.csv`).
- **Edge cases** read beside the samples: the first and the last article of the main work and of the Supplement, letters, a word
  that refers to a later page, articles whose text DSAL cut, lost numbers, and signs without a font (13 articles).
- **Links.** Of 200 random links 4 were wrong. The 589 choices between homonyms that rest on the meaning alone were read (48
  corrected), and so were the 1,350 pairs in which a compound and its Sanskrit member share no meaning (about 95 corrected). After
  that, 100 random links had no error.
- **What is left.** In a compound of two Tamil words that the book does not number, a homonym can still be wrong; by the samples
  that is about one link in a hundred. About 16,000 loans have no link, mostly learned Sanskrit words that Turner does not list,
  and 16,400 words no origin at all, mostly because the book gives none.

## Build and tests

All stages of `make all` were run on main at `740cba55` with and without this source, and the tables compared row by row. One
link of Singh's Panjabi dictionary stopped every build of that commit; both copies had the repair that pull request 61 has
brought to main since.

- **Words and links.** `forms.csv` grows from 1,365,628 to 1,483,108 rows and `edges.csv` from 613,246 to 745,176. All 117,480
  new words and 131,930 new links are this source's; no word, link or address of another source changes. Every link of the
  installed file arrives with the relation it should have: 93,282 to the parts of compounds, 16,006 to the word that a word is
  derived from, 3,975 variants, 7,700 loans and 10,967 under DEDR. Of the 75 words of DEDR's appendix the build makes 69 loans
  of the Indo-Aryan word behind the set, as it should, and the other 6 stay with the two sets that Jambu takes to be Dravidian.
  After this build 57 loans were moved to another headword of CDIAL and 8 lost their link (see "Decisions to review"); no other
  row changed.
- **Meanings.** 31,482 of the new words are linked to a concept; 15 concepts are new. For 502 words of other sources a link
  to a meaning changes (437 are lost, 136 are new), because `concepts.py` looks up one spelling for all meanings that differ
  only in capitals, and with this source that is *female* and *itch* instead of *Female* and *Itch*. The largest groups are
  214 words glossed 'female', which leave FEMALE PERSON and stay under FEMALE, and 145 glossed 'itch', which leave ITCH and
  stay under ITCH (CAUSE ITCHING OR FEEL ITCHY).
- **Sound changes.** No derivation of an Indo-Aryan word and no sound rule changes. 68,603 lines of alignments between Tamil
  words and their DEDR entry are new.
- **Spelling.** `errors.txt` is empty; every letter has a rule.
- **Site.** The builder of the site's database (jambu at `9436d99`) takes all 117,480 words, in nine minutes and with 4.7 GB
  of memory. Packed, the database grows from 81.2 to 103.0 MB, of which a visit reads 0.15 MB at the start. In a local copy,
  the pages of 23 words, the Tamil page, the page of the source, entry d4711 and a search show what the tables have. Two
  faults of the builder showed up there: where a word cites two books, its etymology was credited to the first of them by
  name (to DEDR for 9,880 words of the *Lexicon*), and variants whose word follows later in the table stood at the top of the
  lists. Pull request 21 of jambu repairs both for all sources.

The whole test suite on these tables has 4,306 tests, and 4 fail. This source's own 70 pass.

- `test_attestations.py::test_known_words_of_the_compiled_tables` did not know the signs of the cited texts. Pull request 66 has
  added all 825 to `data/texts/sigla.csv` since. With its list, `attestations.py` finds texts for 61,722 words of the *Lexicon*,
  and the tests of that file pass on the same tables.
- `test_carter_sinhala_1924.py::test_the_snapshot_reproduces_the_installed_files` fails on that commit without this source too.
  Pull request 60 has repaired it since.
- Two tests of `test_singh_panjabi_1895.py` compare the link that both copies had repaired with the importer's table, where pull
  request 61 has repaired it since.

After the merge with main at `ac4eac3f`, the tests of this source and those that look at every source
(`test_source_checklists.py`, `test_sound_profiles.py`, `test_dialects.py`, `test_tag_list.py`, `test_entry_text_sources.py`,
`test_attestations.py`, `test_dravidian_loans.py`, `test_form_note_policy.py`) pass on the committed tables. `source_meta.py`
and `profile_policy.py check` pass.

## Not done here

- The compiled tables in `cldf/` are not in this change. They follow with the next "Rebuild the tables".
- The live site and its database (checklist, section 13) wait for that rebuild.
- Words of the Supplement are not matched with those of the main work, and the 16,400 words without a link not with other
  dictionaries.
