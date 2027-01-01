# Loans in the Munda lists, and kerī 'mango' (2026-12-31)

This is the review of links that were added to words already in Jambu. No source and no form is new.

| | |
|---|---|
| Lists | the 19 Munda lists of 2026-12-31 other than Campbell's Santali dictionary (`20261231-munda-batch.md`, `20261231-orissa-munda.md`), and a few words of Campbell's |
| Written | 7,107 loans in the 19 etymology sidecars, 19 links in Campbell's (18 loans and one Munda word), two for each of 39 words kerī and kairī 'mango', and seven links of Munda words to Munda etyma in other lists |
| New file | `data/other/params/20261231-munda-loan-donors.csv`: 374 source words that CDIAL lacks. 12 of them came on 2027-01-01 in place of records of the older Nihali file, which were withdrawn |
| Tests | `tests/test_munda_batch_2026.py` |

## The loans

| list | words | Munda etymon | in CDIAL | other loan | open |
|---|---:|---:|---:|---:|---:|
| Kharia, Peterson 2009 | 4,385 | 278 | 1,240 | 302 | 2,565 |
| Gutob, Living Dictionaries | 7,163 | 147 | 718 | 69 | 6,229 |
| Kherwarian, Kobayashi et al. 2003 | 3,502 | 1,215 | 560 | 124 | 1,603 |
| Juang, archive of 2004 | 1,571 | 92 | 506 | 44 | 929 |
| Korku, Nagaraja 1999 | 2,379 | 132 | 436 | 95 | 1,716 |
| Korku, archive of 2004 | 2,561 | 140 | 427 | 120 | 1,874 |
| Gtaʔ, Living Dictionaries | 6,025 | 91 | 387 | 63 | 5,484 |
| ten languages of Orissa, 2002 | 2,817 | 519 | 382 | 50 | 1,866 |
| Gutob, archive of 2004 | 2,225 | 178 | 341 | 17 | 1,689 |
| Ho, Living Dictionaries | 2,567 | 336 | 245 | 118 | 1,868 |
| Santali, Minegishi and Murmu 2001 | 1,253 | 283 | 200 | 46 | 724 |
| Sora, archive of 2004 | 5,197 | 302 | 186 | 32 | 4,677 |
| Remo, archive of 2004 | 1,238 | 65 | 126 | 11 | 1,036 |
| Turi, Osada 1991 | 524 | 159 | 65 | 10 | 290 |
| Santali, Living Dictionaries | 457 | 126 | 51 | 4 | 276 |
| Gtaʔ, Mahapatra | 1,283 | 49 | 50 | 3 | 1,181 |
| Remo, Living Dictionaries | 946 | 60 | 31 | 2 | 853 |
| Sora, Living Dictionaries | 1,293 | 72 | 24 | 7 | 1,190 |
| Korku, Living Dictionaries | 68 | 17 | 13 | 2 | 36 |
| **all** | **47,454** | **4,261** | **5,988** | **1,119** | **36,086** |

A word is a row that is not another spelling or a derivative of a row. Those follow the word that they belong to.

**How they were found.** The words were compared in three ways: with the headwords and all words of CDIAL by a
program that weighs sound and meaning, with the loans already linked in the neighbouring languages, and
with every Indo-Aryan word in Jambu and in Praharaj's Odia dictionary that has an origin. Claude read about
13,000 proposals one by one. About 40% of the best thousand of the last comparison were right, 15% around the
3,000th and 8% after that, where the reading stopped. So some loans are still open, but not many obvious ones.

**What a link says.** It names the entry from which the word comes in the end, and not the language that
gave it to Munda. The kind is `borrowed`. The note says whether the source itself marks the word or compares
an Indo-Aryan one (1,945 words), only calls it a loan (66), or says nothing (3,977).

**Words that CDIAL lacks.** 834 come from Persian, Arabic or another language beyond India, mostly through
Hindi or Odia, 200 from English, four from Portuguese, and 81 are Indo-Aryan. Where Jambu had
the source word, the link leads there. For the others the new file has it, with the page in Platts (264),
McGregor or Praharaj. An English word cites the lists that have borrowed it. The build turns the keys of this
file into permanent IDs.

## Decisions to review

- **An ending of Sanskrit in Munda.** Santali `sutəm` 'thread', `datrom` 'sickle', `catom` 'umbrella', `gotom`
  'ghee', `disom` 'country', `dinəm` 'daily' and others end in -m where Indo-Aryan has nothing. It is
  the Sanskrit ending -am (*sūtram, dātram, chattram, ghṛtam, dēśam*). 60 words of the 19 lists and nine of
  Campbell's have it, and their notes say so.
- **kerī and kairī 'mango'.** 39 words of western Indo-Aryan lists. 16 were linked to CDIAL 3475 *kēsarin* 'lion', one
  to 2804 *karīra* 'bamboo shoot'. Aryaman decided on 2026-12-31: the first origin is Proto-Munda
  *k₂aˀc[e/ə]r* 'unripe mango' (Kharia `kayar`) as an uncertain loan, the second is 2805 *karīra* 'caper bush',
  from which Platts derives the word. Against the Munda word speaks that it is known only
  from the east, and kerī from the west. The compound `amkeɾi` 'ripe mango' has no link.
- **Five Munda words for 'unripe mango'** (Remo `ager`, Gutob `ayʔer`, Gorum `a?yer` twice, Kharia `kegər`) now
  lead to the same set. Rau cites such words from other books, not these records, so the source of the link is
  Jambu. Four more wait for the next work on the older lists: Sora and Juray `ajɛ` in Zide 1982, Remo `ager` and
  `ayer` in Bhattacharya 1968. The tests of these two lists want every link to be in the committed tables.
- **`parom` 'across, to cross'** goes with Rau's *pəˀt* in Ho, Korku and Campbell's Santali, because Rau cites
  Mundari and Ho `parom` there. It may as well be Sanskrit *pāram* 'to the other side' with the ending
  above (CDIAL 8100).
- **Words left open on purpose** may as well be native (`daru` 'tree', `gaḍa` 'river', `pusi` 'cat', words for relatives),
  imitate a sound, are compounds with a native part, or fit two entries equally well.
- **One loan is uncertain:** Sora `siŋgɛr` 'ginger' and CDIAL 12588 *śṛṅgavēra*.
- **Five Korku words are left open** although their source is plain: `tirip` 'sunshine', `vaṭana` 'pea', `cavḍi` 'meeting
  house', `payli` 'a measure' and `tiphan` 'seed drill' are Marathi, and Molesworth has them (pp. 381, 744, 280, 510,
  380). His words have no origin in Jambu themselves, and the build only takes a link to a word that has one.

## Quality

- Words of the same sound and meaning were compared across the lists, and the disagreements settled.
- No word has both a Munda etymon and a loan link, and no loan is a spelling or a derivative of another row.
- The 362 new source words were looked up on their pages.
- 90 links drawn at random at the end were read again, and all hold.

## Build and tests

- A full local build takes every new row. Each link leads to the entry that its row names, and each of the 362
  source words became an entry of its own with a permanent ID.
- Compared with a build without this work, no link of any other word changes. The 17 old links of kerī and
  kairī are gone.
- All 4,743 tests ran on that build, and 4,740 passed. Two of the other three had counted nine English words as
  part of Turner's Nepali dictionary, because they cited it; they now cite the lists that borrowed them. The third
  needs the checklists that `audit_source_ingestions.py` writes, a step that the local build had left out. All
  three pass now.

## Not done here

- The compiled tables, `data/form-identities.csv` and the browser database are not part of this change. The links
  show in Jambu after the next rebuild.
- The 36,086 open words. Many are compounds, sentences in the Living Dictionaries, or words known from one language only.
- The older Munda lists, with about 74,000 words without an origin. Words with the Sanskrit ending -am are there too
  (Kharia `khuram`, Juang `sindiram`).
- Molesworth's own `kairī` has no origin yet.
