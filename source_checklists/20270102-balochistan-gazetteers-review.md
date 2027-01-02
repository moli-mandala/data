# Four gazetteers of Balochistan, 1907 (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was read in full and followed for `data/other/forms/20270102-balochistan-gazetteers.csv`. The
package `raw_data/balochistan_gazetteers_1907/` has a README, a per-record audit, a manifest and a seeded sample. The purpose is
that of the other sources of Sindh: a comparison with Kholosi, for which older words of Lasi and of the Jatki of Balochistan were
wanted.

## Source

*Baluchistan District Gazetteer Series*, volumes II (Loralai), III (Sibi), VI (Sarawan, Kachhi and Jhalawan) and VIII (Las Bela),
all of 1907 (`balochistan-gazetteers1907`). The README of the package gives the compilers, the scans and how the page of a scan is
found. The books are out of copyright.

The lists are appendices: “vernacular terms used in agriculture and by flock-owners”, and those on revenue. They stand on II
357–369 and 375–400, III 321–369, VI 243–258 and VIII 211–215. Two more places were typed: the list of everyday words of Waneci,
Khetrani and the Pashto of Loralai on II 71, and the Lasi words in the running text of VIII 64–170.

The other volumes of the series were looked through. I (Zhob) and V (Quetta-Pishin) have such lists for Pashto and VII (Makran and
Kharan) for Balochi. They stand in `WANTED_SOURCES.md`. Bolan and Chagai has none.

## What became of the records

The typed pages have 2,047 entries, most of them with the words of two languages side by side. Taken apart, and with the words
that a volume prints twice counted once, they are 2,901 words: Pashto 1,204, Jatki 761, Lasi 421, Khetrani 263, Brahui 180, Waneci
61, Balochi 11. Where two volumes or two places have the same word with the same spelling and meaning, they became one row with all
its pages and dialects. That leaves 2,703 rows, and all are in the source file. `words.tsv` has one line for each.

Left out, and not counted above: the words that only the running text of II, III and VI has, and the names of places, clans and
landholders.

## How the rows were checked

- **Against the print, twice.** The lists were typed from page images. All 110 pages of lists were then looked at a second time
  beside the typed rows. That corrected one accent, one meaning and one place (*Awándo*, III 337, belongs to Nasirabad).
- **Against the machine's reading.** archive.org has a machine-read text of each volume. A program looked for each typed word on
  its page there. It found 1,702 of 3,140 pairs of a word and a page as typed, and 473 more that differ only by the usual
  misreadings of letters with an accent. The others were compared with the image. 15 pages have no usable machine text and were
  read with more care.
- **The running text of Las Bela** is in italics that the scan blurs, so its doubtful words were enlarged. That corrected
  *rachdhak* ‘large seine’ (VIII 95) and *dillá* ‘pitcher’ (VIII 126).
- **Words beside words.** Like words of all lists were put side by side, with their meanings and origins. 51 words that a list
  prints twice, such as *Nali* and *Náli* ‘drill’, are tied to each other.
- **Two tests keep watch** over the spelling: every sign of the books has a line in the sound profiles, and the words with a
  second accented spelling keep their tie.

## Transcription decisions to review

- **Two profiles.** `gazetteers-indo-aryan` reads Lasi, Jatki and Khetrani, and `gazetteers-pashto` Pashto, Waneci, Balochi and
  Brahui. They differ in *kh* and *gh*, which are breathed stops in the first and *x*, *ɣ* in the second. Words that go against
  this, such as Jatki *kharíf* ‘autumn harvest’ and Pashto *khumbi* ‘mushroom’, have a line of their own.
- **Long vowels** are long only where the book has an acute. A missing accent is no evidence of a short vowel.
- **Retroflex letters** are not restored. Jatki *ghora* ‘horse’ has a plain *r* here, and so has every such word. The link shows
  which sound is meant.
- **Nasal vowels** are written with *n* in the books, and it stays an *n*.
- **Jatki** is two languages in Jambu: that of Sibi and Kachhi goes with Siraiki, and that of Nasirabad with Sindhi, by its
  sounds and words. Both are dialects named after the place.

## Etymology

The books give no origins. All were assigned here:

| | Words |
|---|---:|
| Inherited: an entry of Turner for Lasi, Jatki and Khetrani | 687 |
| Inherited: another entry, mostly a Proto-Iranian or Proto-Indo-Iranian one for Pashto and Waneci | 103 |
| Inherited: an entry of the *Dravidian Etymological Dictionary* for Brahui | 10 |
| Loans | 699 |
| Forms of another word, which take its origin | 67 |
| Made from another word of the books | 54 |
| Open | 1,083 |

- **Evidence.** `links.csv` names the word of a sister language that shows each origin, such as Sindhi *satʰirī* ‘sheaf’ for Jatki
  *sathri*. `loans.csv` has the loans whose source word is a row of another source. The 16th column of the source file names who
  stands behind a link.
- **Lenders.** Persian 325, an Indo-Aryan language that is not named more closely 183, Arabic 110, Hindi 30, Balochi 18,
  Siraiki 16, Pashto 6, Sindhi 6, Sanskrit 3, Panjabi 1, Urdu 1. 478 loans hang on a source word, and 205 on the entry of the old
  word that was borrowed. 16 name the lender only, because its word is a row of no source, such as Balochi *phugh* ‘chaff’.
- **Loan or inherited.** The rule is that of the other sources of Sindh: where Turner lists the same word as inherited, it is
  inherited here, unless its form speaks for a loan. Terms of revenue and law are mostly Persian or Arabic.
- **The links were read twice**, the second time with the comparison word and its meaning beside each. That replaced some 200
  comparison words by better ones and corrected some 50 origins.
- **The open words were read once more**, each beside the words of its sister languages that sound like it and belong to the same
  kind of work: Siraiki (Jukes, Singh), Sindhi (Mewaram), Panjabi, Pashto (Raverty) and Balochi (Mayer 1910). That gave 213 more
  origins, such as Jatki *ráo* ‘flood’ from *raya* ‘current’ (10638), Lasi *agawán*, the star that goes before Canopus, from
  *agrayāvan* ‘going before’ (78; Sindhi *agvāṇu* ‘guide’) and Pashto *lor* ‘sickle’. 97 of them are marked `uncertain`. Like words
  of two lists were then compared again, so that they have the same origin.
- **Beside the newest sources on Sindh.** The seven sources of #143, which came to `main` after the builds, have some of the same
  words. That gave Khetrani *lasi* ‘small sickle’ an origin (10992-2, uncertain) and another one to three words: Lasi *jut* ‘land
  that a pair of oxen can plough’ is *yuktá* (10479), as Lari *jut* ‘pair of oxen’ is, and Jatki *lur* ‘flood’ and *lura* ‘rain
  water’ go with Lari *luṛ* ‘muddy water’ (11080, uncertain) and not with Persian *lor* ‘torrent’.

224 rows are marked `uncertain`. Choices that somebody else might make differently:

- Arabic words that came through Persian are given to Persian where Steingass has them and the meaning is the Persian one.
- Words of Brahui and Pashto for tools and crops that are shared with Siraiki are taken as loans from Indo-Aryan, also where no
  sound shows it.

## Not resolved

- **1,083 words without an origin:** Pashto 560, Siraiki 172, Lasi 113, Khetrani 78, Brahui 56, Sindhi 53, Waneci 46, Balochi 5.
  Many are names of soils, diseases of crops, marks on the ears of animals and plants.
- **Waneci.** Only 15 of 61 words have an origin. Four of the eleven everyday words of II 71 are in the list of Waneci of 1992 too
  (Hallberg) and agree with it: *mér* ‘sun’, *piár* ‘father’, *spa* ‘dog’, *shwa* ‘milk’. A comparison with the Waneci that
  Elfenbein describes is still to be made.
- ***Tob, toba*** ‘wheat chaff’ (III 369) is printed with a *b*. Panjabi *toh, tohā* ‘chaff’ shows that it was probably set for *h*.
  The rows keep the print, and the link is marked `uncertain`.
- **Aspirates in Pashto.** A few words of the lists, such as those for Indian crops, may have been said with a breathed stop where
  the profile reads *x*.

## Languages and dialects

No new language. 14 new dialects: the Jatki of Sibi and of Kachhi under Siraiki, that of Nasirabad under Sindhi, and the Pashto of
eleven places. Pashto words that a volume gives to no place belong to the district as a whole. The coordinates are those of the
places.

## Build and tests

Two complete builds of `main` at 6b4120dc with #159, without and with this source, were compared row by row.

- `cldf/forms.csv` grows from 2,576,169 to 2,578,872 rows, by exactly the 2,703 of this source. No other row changes, and no
  older word gets another link or another meaning.
- 1,603 words have one link each, as the source file gives it: 797 to an entry, 685 to the word they are borrowed from, 67 to
  their main form and 54 to the word they are made from. The 16 loans that name only the lender have none.
- 485 words join a meaning of the concept list. No form has a sign without a sound.

#143, #146 and #157 came to `main` after the builds. They are merged here, and four origins changed, as told above. The tests
that this source can touch were run again on the joined state. The results of the whole suite on the tables of the second build
are in the pull request.

## Gates not run

- The compiled tables in `cldf/` are not committed, because that is done on request.
- The browser database was not refreshed or inspected, for the same reason.
- `audit_source_ingestions.py` was not run for the commit. Its checklists would name the whole rebuild, which waits. The
  file is registered there.
