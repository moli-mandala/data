# Gwynn's Telugu dictionary (2026-12-31)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addenda for dictionaries, websites and
etymological sources. Details are in the
[package README](../data/other/forms/raw_data/gwynn_telugu_1991/README.md); this is the review.

| | |
|---|---|
| Source | J. P. L. Gwynn, assisted by J. Venkateswara Sastry, *A Telugu-English Dictionary*, Delhi 1991; the digital edition of Digital Dictionaries of South Asia (DSAL), 574 pages copied on 2026-12-31 |
| Permission | via the SARVA project; the page copies are not redistributed |
| Citation key | `gwynn1991` |
| Installed | `data/other/forms/20261231-gwynn-telugu.csv` (30,669 rows) and `.yaml`, `append_order` 169; its etymology sidecar (1,307 links) and entry texts (5,162); 26 English source words in `data/other/params/20270101-telugu-loan-donors.csv` |
| Package | `data/other/forms/raw_data/gwynn_telugu_1991/` |
| Profile | `conversion/gwynn-telugu.txt` |
| Tests | `tests/test_gwynn_telugu_1991.py` |

## From articles to rows

DSAL has 27,674 headings. Two of them repeat the running head of a page, and one article stood inside
the article before it, which leaves 27,673 articles. They give 27,602 rows for the word that an article is
about, 965 for other words with the same meaning in a heading, 2,066 for other spellings and 36 for
inflected forms. The audit has every article with its text, repairs, rows and links, and the words
considered for a link.

| rows | |
|---|---:|
| under an entry of DEDR | 5,794 |
| under an entry of DBIA, or of DEDR's appendix of loans | 446 |
| under several of these entries (sidecar) | 233 |
| borrowed from a Tamil, Kannada or Tulu word of a DEDR entry (sidecar) | 8 |
| borrowed from an Indo-Aryan headword of CDIAL (211 of them in the sidecar) | 4,556 |
| borrowed from a source that CDIAL lacks (572 of them in the sidecar) | 849 |
| other spellings and forms of another row | 3,296 |
| derived from another word | 3,951 |
| compounds of two or more words of the dictionary | 7,895 |
| without a link | 3,641 |

## Decisions to review

- **All links are Jambu's own**, made by Claude Opus 5.6, and no person has checked them. Each link names that
  version as its source, after the work that it rests on (`CDIAL[13917];claude-opus-5-6`). Gwynn names the lending
  language of 38 rows and says of 21 words what they are made from. Everything else comes from comparing his
  words with those of DEDR, DBIA, CDIAL and the dictionaries of Brown, Kittel, Platts and Molesworth.
- **Dravidian entries.** A word goes under the entry where Burrow and Emeneau print the same Telugu word
  with a meaning in common (3,014 words). 3,472 more were placed by hand, each with its reason in
  `editorial.csv`: 320 where the two books word the same meaning differently, 13 where only one of several
  entries fits, 1,142 where the entry has the word in another spelling or form, 1,764 formed from another
  word of the dictionary that has the entry (`gaTTipaDu` 'to become hard' from `gaTTi`), and 233 that belong
  under several entries. 272 words with the same form and another meaning are not linked.
- **Words that DEDR has only from other languages.** Some 145 of these stand under an entry that has no such Telugu
  word, and the reason names the word of another language that supports the link (`isaka` 'sand', Kannada iska). Eight
  are recorded as loans from Tamil, Kannada or Tulu, because their meaning or a sound shows it (`tamiLam` 'the Tamil
  language', `tayru` 'curds'). More of them may be such loans.
- **Derived words.** Words formed from a Dravidian one have a link of their own to the entry of their base
  word, as in DEDR, which lists such derivatives as words of the entry. Where the base word has several
  entries, the derived word gets the one whose sense it continues. Words formed from a loan, or from a word
  whose origin is not known (3,910, such as `kaSTapaDu` 'to toil' from `kaSTam` 'difficulty'), are derived
  from that word itself. This includes Sanskrit derivatives that Turner lacks (`paaNDityam` 'scholarship' from
  `paNDita`). Many of those, and of the Sanskrit compounds, were probably borrowed ready-made. The link says
  from which words they are made, not in which language.
- **Compounds.** 7,916 words are made of words of the dictionary and have all of them as their parts, as in the
  *Tamil Lexicon* (`cintapaNDu` 'ripe tamarind' from `cinta` and `paNDu`): 7,734 of two words, 178 of three and
  four of four. Only words without an entry in DEDR, DBIA or CDIAL are split. An ending or prefix with an article
  of its own in Gwynn counts as a part (`kaari` 'doer').
- **Compounds of which Gwynn has only one word.** 569 words are derived from the one word that has an article, and
  the reason names the other part: `kamalaapaNDu` 'sweet orange' from `paNDu` 'fruit', with Hindi kamlā before it.
  In 176 of them the other part is not clear, and the reason says so.
- **Two words in one heading.** Gwynn puts synonyms side by side (`garbhawati, garbhiNi` 'pregnant woman').
  As variants they would all take over the origin of the first word. All headings were read, and 977 words in
  894 of them have a row and an origin of their own. Spellings of one word stay variants.
- **DEDR before DBIA.** Where both have the word, DEDR counts, because it is the later book (`gavva`
  'cowrie', d1342).
- **Two Sanskrit words in one article of DBIA.** Its set leads to one of them. Nine words of Gwynn's that come
  from the other one are linked to that one: `udayam`, `udayincu` (udayá), `kiirtana`, `kiirtanam` (kīrtana),
  `koTaaru` (kōṣṭhāgāra), `khaNDitangaa` (khaṇḍitá), `daywam` and from it `daywatwam` (daíva), `muNDanam`
  (muṇḍana). Data PR 98 does the same with DBIA's own words.
- **Loans from Indo-Aryan.** 4,573 pairs were read. In 1,830 the two definitions have no word in common, and
  the link rests on the form and on knowing the word (`aŋkam` 'digit, act of a play', aṅká 'hook'). 264
  lookalikes were left out. A link names the word from which the loan ultimately comes, not the language
  that passed it on. In 703 pairs the word has changed its shape (`rakkasi` 'demon', rākṣasī), and
  `loans.csv` then names a word of another language under the same entry that has this shape.
- **Verbs in `-incu`.** 454 go to the Sanskrit verb or, where Turner has only the noun, to the noun
  (`preemincu` 'to love', prēmán). This is the rule of the Kannada verbs in *-isu* in KEED.
- **Loans whose source Turner lacks.** 849 words, most of them from Persian, Arabic, English, Marathi and Hindi, are
  linked to the place where Jambu has the source word (`donors.csv`). No second record was made for a word that Jambu
  had already: 359 go to the source word that KEED prints for the same Kannada loan, 195 to a record that was made for
  loans of other languages, 270 to a word of another dictionary, such as Molesworth's Marathi and Platts's Urdu one, and
  26 to 26 new records of English words. The language of the source word says in which form Jambu has it. Whether Telugu has the word from Urdu,
  Marathi, Kannada or straight from Persian is mostly unknown and is not claimed.
- **Not linked:** learned Sanskrit words that neither Turner nor another source in Jambu has and that are not made
  from a word of the dictionary, and words whose origin was not found although each was read beside Brown, Kittel, the
  Tamil Lexicon and Platts. So 3,641 rows without a link do not mean 3,641 words without an origin. 38 of these words
  are also in Kannada, Tamil, Marathi or Gondi (`roNDi` 'haunch') and wait on a list for cognate sets of Jambu's own.
- **`mukham` 'face'** was under DEDR 4889 because Gwynn lists `mogam` beside it. Now `mukham` is a loan from Sanskrit
  múkha (CDIAL 10158), and `mogam`, Telugu's own word, keeps the entry of DEDR.
- **`same as Y`.** The word takes the meaning of `Y`, with a note that says so. It is a variant of `Y`
  only if it is the same word in another spelling.
- **Transcription.** Vocalic r is `r̩`, as in CDIAL's Sanskrit, while the profile of DEDR writes `ṛ`. Gwynn's
  `EE`, an open vowel that Telugu script does not show, is `ǣ`.
- **Register.** "class." and "literary" have the tag `formal`, the nearest that Jambu has, and the exact word
  stands in the notes.
- **925 repairs.** Each was decided on the image of the printed page. 332 of them correct the book
  itself. `corrections.csv` lists them all.

## Languages and dialects

No new language and no new dialect. "dial." names no place in this book and is the tag `dialectal` (421
rows).

## Quality

- Six random samples, 164 articles, were read field by field against the images of the printed pages. They
  showed two faults: a printed dash that DSAL types as two hyphens, and a headword whose Telugu script in
  DSAL repeats a misprint of the book's roman spelling. Both were searched for in the whole book and
  corrected. The last sample, 30 articles, has none (`sample-review.csv`).
- Links drawn at random were read once more. All 90 of the first pull request were right. Of 78 that the second one
  adds, three named the wrong base word or ending; they were corrected, and the list was searched for more of the
  kind. Of 113 drawn after that all are right, and so are all 360 drawn from the third one and all 105 drawn from the
  fourth. Of 250 drawn from the fifth, two were wrong: `cawimarugu` 'to be infatuated' had `marugu` 'concealment' in
  place of `maragu` 'to have a liking for', and `allanta` 'some' had `ala` 'wave' in place of `alla` 'that'. So all
  19,700 links between words of the dictionary were searched for a headword one letter away whose meaning fits better,
  and two more were corrected. Before that, the 300 pairs of the fourth one that differ most in sound or meaning had been read again, and
  two were corrected.
- In the third one the 225 compounds that look least like their parts were read again, and one was wrong.
  Every compound was compared with the like headwords beside the one that it leads to. Eight led to the
  wrong one of two such words (`kaaNDa` 'rite' and `kaaNDa` 'chapter') and are corrected.
- The English text of all 1,148 columns was aligned with a machine reading of the page images, and so
  were the headwords and the Telugu words in the examples. Every difference that could be a fault of
  DSAL's text was looked at on the page.
- The Telugu script was compared with the roman spelling of every form. The alphabetical order was
  checked, and every cross-reference leads to an article or is decided by hand.
- All 4,573 pairs with words of CDIAL and all 850 with other source words were read, and so were the 1,630 links to
  DEDR and DBIA that rest on the fewest shared words (six were wrong), and the words that agree with them in form but
  not in meaning.
- The links were compared with those of five other sources, and every difference was read. 2,673 loans go to the same
  headword as in the Kannada dictionary KEED and 50 to another one, 3,811 and 71 in Kittel's Kannada dictionary, 492
  and 37 in the Dravidian lists of data PR 49. Of the words from Persian, Arabic and English that Kittel's dictionary
  shares (data PR 111), 266 have the same source there, and 14 are other words of like spelling. 633 words go
  to the same entry as in Krishnamurti's Telugu words of farming and 20 to another one, 329 and 9 in Donappa's of
  fishing (data PR 95). In the first two pull requests the comparisons also showed 71 loans and 26 other links that
  had been missed or were wrong. What still differs are words that are only spelled alike, and a few where DEDR goes
  before DBIA or CDIAL.
- **An error in that comparison.** At first this file said that no loan differs from Kittel's. The script could not
  see a difference, because it looked up Gwynn's meanings under a wrong key. It also passed over the vowel `r̩`, which
  KEED and Kittel write in other ways. After the repair all differences were read, and seven loans go to another
  headword or section (`pariweeSam` 'halo round the sun').
- **Brown's dictionary.** C. P. Brown's *Telugu–English Dictionary* of 1903 marks where a word comes from. In 460
  cases its mark contradicts the link here. All were read, and four links changed, such as `keeki` 'peacock' (Sanskrit
  kēkā 'peacock's cry').
- **Like headwords.** For 800 of the loans CDIAL has other headwords of the same spelling, and each loan was read
  beside them. The 877 loans whose meaning is worded differently were read beside headwords of nearly the same
  spelling as well. Four more stood under the wrong one (`bhṛngam` 'large black bee' under the shrike).
- **The same test on all dictionaries.** The 70,936 loans from Turner's entries that Jambu then had were compared with
  his other headwords of the same spelling. Besides three of Gwynn's, two led to the wrong one and are corrected:
  Bengali *bēṇi* 'braid' in Biswas's dictionary (12093 in place of 12094, 'confluence of two rivers') and Braj
  *markaṭī* 'spider' in the Dictionary of Bhakti (9883, in place of the word for 'monkey').
- The importer refuses a repair whose text it cannot find exactly once, two repairs that overlap, a key
  that is used twice, and a line of `editorial.csv` that has no effect. The tests follow every row and
  every link into the compiled tables.

## Build and tests

The first pull request (data PR 57), on main at 72fc524b:

- **Full build** (`make all`), compared with main's tables row by row: 30,669 words, 12,572 links and 5,162
  texts are new, and all of them belong to this source. No word, link, address or permanent ID of another
  source changes. Telugu grows from 9,583 to 40,252 words. `errors.txt` is empty.
- **Links to meanings:** 12,037 of the new rows are linked to a concept. For 570 words of other sources these
  links change, because `concepts.py` looks up one spelling for all meanings that differ only in capitals,
  and a new source can change which. 'Get up' now gives WAKE UP and no longer STAND UP (204 words).

The second one, with 1,452 more origins:

- **Full build** on the same commit, compared with the build of the first: 1,460 links are new, 14,032 in all,
  and four of Gwynn's own have another rank or citation. Apart from the corrected headword *puruṣuḍu*, the
  words, their addresses, the texts, the links to meanings and everything that belongs to other sources are
  the same.
- **Newest main**, at 77f6a296: every row and every link is in the tables there, too.
- **Test suite** on those tables: 4,368 tests pass and 30 are skipped. Three fail. Two of them
  (`tests/test_reconstructions.py`) look for the names of new Munda entries in the links, where the build
  has put their permanent IDs; data PR 68, merged since, repairs them. The third
  (`tests/test_cldf.py::test_nuristani_group_heads_and_attestations_align_to_cdial`) needs the sound
  derivations, the slowest step of the build, which was left out here because it concerns Indo-Aryan words
  only. It passes on the full build above.
- A second run of the importer on rebuilt tables gives the same files. Only the checksums of the tables that
  the package's `manifest.json` records differ.

The third one, with 10,432 more origins:

- **Full build** of main at 16e31007 with this change, compared with the build of main itself: no word is added
  or lost, and every word keeps its permanent ID. All 31,755 links that this source then had are in the tables,
  17,723 more than before.
- **Newest main**, at 52e70949, where data PRs 83, 84 and 86 to 90 are merged: a full build with the final
  version has all 30,669 rows and all 31,756 links. Since the build before, nine words have gone to the second
  Sanskrit word of their article in DBIA, to agree with data PR 98, and `aawṛttangaa` 'periodically' has its
  origin.
- **Outside this source**, the heads of four entries of DEDR change. 397 'ollock' (*\*āẓāk-*) and 3363 'Tulu'
  (*\*tuḷ-*) get a reconstruction, because the Telugu word below them is now a loan from Tamil or Tulu. 2157 and
  5000 lose theirs, which is made for Tamil, Malayalam and Kannada, because *gollam* 'deep pit' and *molalu*
  'piles' now stand below them too. Malayalam *cēra* 'close, over against' goes from the concept SHUT to NEAR.
  The texts, the addresses and the words of all other sources are the same.
- **Test suite** on the tables of the first of these builds: 4,766 tests pass, 30 are skipped and one fails.
  That one counts the Burushaski words that Turner compares (`tests/test_burushaski_comparisons.py`). It
  failed on main's own build as well, and data PR 89, merged since, repairs it. After this run 18 words
  changed, most of them to agree with data PRs 87, 95 and 98, and the importer learned the heads of the
  branches. The 40 test files that can notice that ran again on the build of 52e70949: all 781 tests pass.
- **Final version**, on main with everything up to data PR 103: a full build has all 30,669 rows and all 31,767
  links, 17,735 more than before. Among the pull requests that came in with it is data PR 94, which repairs the
  words of DEDR and adds a rule for the meanings of all sources (`gloss_policy.py`). No link of this source
  leads to an address that it retires, the rule changes none of these meanings, and the four entries named above
  keep the heads that they have here. 59 test files with 1,570 tests pass on these tables. Data PRs 108 and 112,
  merged since, touch neither words nor links.
- **On the committed tables**, which lack the new links until the next rebuild, this source's own tests pass.
  The whole suite runs there in the check of the pull request.
- A second run of the importer on the rebuilt tables gives the same words, links and audit file. Before the repair
  of `link.py` it stopped there.

The fourth one, in the same pull request, with 781 more origins:

- **Full build** of main at 0b444344 with this change, compared with main's own tables, those of data PR 113: 42 rows
  are new, the source words of `data/other/params/20270101-telugu-loan-donors.csv`, and none is gone. All 30,669 rows
  and all 32,554 links of this source are there, 18,522 more than before. Outside this source the same four heads of
  DEDR and the same Malayalam word change as in the third one, and nothing else.
- The build writes the permanent ID of a record into the sidecar in place of its name (`loan-munda-marham`), in three
  lines. A test that did not know this failed on the new tables and is repaired. The importer finds the same links
  there as before.
- **Test suite** on those tables: all 5,675 tests pass, 30 are skipped.

The fifth one, a pull request of its own, with 2,044 more origins:

- **Full build** of main at 3c4f1bdf with this change, compared with a full build of main itself: all 30,669 rows
  and all 35,392 links of this source are there, 2,838 more than in the fourth one. 15 English source words are new
  rows, and 31 records of Hindi-Urdu words are gone, because the loans lead to the rows of Platts's and McGregor's
  dictionaries now. The pull requests merged since (125, 126 and 131 to 133) touch none of these words and links.
- **Outside this source** two links change, those of Bengali *beṇi* 'braid' and Braj *markaṭī* 'spider', which led
  to the wrong one of two Sanskrit words. The heads of six entries of DEDR (87, 1520, 2499, 2944, 4272 and 5193)
  lose the reconstruction that is made for Tamil, Malayalam and Kannada, because a Telugu word stands below them
  now. It stays below the head as another form.
- **Test suite** on those tables: all 7,016 tests pass, 30 are skipped.

The generated checklist, `source_checklists/manifest.json` and `cldf/references.csv` are left to the rebuild.

## Not done here

- The compiled tables in `cldf/` are left to the next full build, as in the other pull requests that add
  a source. Only the hand-edited `sources.bib` is changed.
- The browser database was not refreshed (gate 13).
