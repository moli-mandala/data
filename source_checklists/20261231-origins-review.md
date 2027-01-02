# Origins for the dictionaries added on 31 December 2026

Ten Indo-Aryan and Pashto dictionaries came into the repository on 31 December 2026 with few links to
Turner's *Comparative Dictionary* (CDIAL), because the books cite no entry of it. This pass gave 143,969 of
their unlinked words an origin. The rows are in the etymology sidecars `data/other/forms/etymologies/<source>.csv`.

| source | words | inherited | borrowed | derived | compounds | corrected |
|---|---:|---:|---:|---:|---:|---:|
| `20261231-praharaj-odia` | 58,996 | 2,767 | 998 | 9,459 | 41,516 | 37 |
| `20261231-carter-sinhala` | 45,628 | 1,211 | 8,134 | 16,107 | 20,176 | 75 |
| `20261231-callewaert-bhakti` | 28,296 | 16,660 | 7,926 | 295 | 3,415 | |
| `20261231-singh-panjabi` | 5,249 | 1,748 | 824 | 2,576 | 101 | 23 |
| `20261231-sen-bengali` | 1,999 | 1,396 | 171 | 202 | 45 | 185 |
| `20261231-turner-nepali` | 1,364 | 458 | 294 | 445 | 167 | |
| `20261231-sircar-ieg` | 1,339 | 814 | 24 | 30 | 471 | |
| `20261231-raverty-pashto` | 601 | | 593 | 4 | 4 | |
| `20261231-macalister-jaipuri` | 331 | 284 | 13 | 30 | 4 | |
| `20261231-maniku-dhivehi` | 166 | 115 | 28 | | 21 | 2 |

The columns leave out 4,256 of the Odia words, which are other forms of a word of the same book (`variant`). The Munda sources of the
same day are not part of this. Links that a source's importer had made stay as they were, except the 322 corrected ones and two in the Nepali importer's `editorial.csv`.

## How a word got its origin

1. **Which entry.** Every word without a link was compared, by sound and meaning, with the headwords of
   CDIAL, all words that already stood under them, and Platts's *Dictionary of Urdu, Classical Hindi, and
   English* (1884), whose Sanskrit etyma are a second witness. The comparison gives each proposal a
   probability. On 1,500 words of Turner's Nepali dictionary, tested without that book's own links, the
   right entry came first in 92%.
2. **Reading.** Claude read the proposals source by source, all of them except the safest ones in the
   *Dictionary of Bhakti*: 15,000 words there have a probability of 0.75 or more, and of 145 such words that
   were read 2 were wrong. Turner's articles decided between entries of the same spelling.
3. **Inherited or borrowed.** What the book itself says comes first ("lw. Sk.", Sen's *tatsama*). Otherwise a
   word is a loan from Sanskrit if it keeps a sound that the inherited words of its language have lost or
   changed (*nadī*, not *naī*), or if Turner's Nepali, Platts, Sen or McGregor mark the same word as a loan.
   A word that shows nothing of the kind is counted as inherited. `Notes` gives the reason, such as "a loan: keeps
   d between vowels". On words that those books mark, the rule agrees with 93% (Turner), 83% (Platts) and
   81% (Sen).
4. **Compounds** have a `component` link to each part, and only if every part has an entry. **Derivatives**
   whose base alone has an entry have a `derived` link.

Sircar's Sanskrit words that are CDIAL headwords are `reflex`, as with the other Sanskrit sources. Pashto is
Iranian, so an Indo-Aryan word there is always `borrowed`. 929 words are `uncertain`: 449 Odia, 238 Sinhala (140 of them perhaps from Tamil),
120 Nepali (mostly Turner's own "cf." and "perhaps"), 61 Panjabi, 33 Pashto, 21 in the *Dictionary of Bhakti*, 6 of Sircar's and
one of Maniku's. The 21 are forms of four words on whose origin the dictionaries disagree: *kāni* 'respect',
*lauṭi* 'to return', *kʰeha* 'dust' and *lesi* 'to light a lamp'.

## Singh's Panjabi

Turner took most of his Panjabi words from this book, so its importer had already linked 7,598 words that CDIAL
prints. This pass took the others.

- 2,089 of the words lead to another word of the book: agent nouns, causatives, wages, diminutives and phrases
  whose base has an origin (*gʰarāṭaṇ* 'the wife of a miller' from *gʰarāṭ*).
- **Loans from Hindi.** Turner lists *haḍḍ* 'bone', *kaṇḍā* 'thorn' and *bannʰ* 'dam' as Panjabi. The book also
  has *hāṛ*, *kā̃ṭā* and *bā̃dʰ*, with the long vowel, the voiceless stop and the *ndʰ* of Hindi. A comparison
  that only asks whether the Hindi word is inherited takes them for inherited too. 62 such words are loans from
  Hindi now, and their notes name the Panjabi word.
- **23 links of the importer led to a homonym**, such as *ḍā̃d* 'ox', which stood under *dardurá* 'frog' and belongs
  to *dāntá* 'tamed', or *jammaṇ* 'birth', which stood under the rennet that curdles milk. They are corrected in
  the importer's `link-decisions.csv`. Three words that the book derives from Persian have their Indo-Aryan
  origin now (*irk* 'elbow', *baiṇt* 'cane', *pʰālsā*).
- 11,111 rows have no origin yet: see the [README](../data/other/forms/raw_data/singh_panjabi_1895/README.md).

## Carter's Sinhala

Two thirds of these words lead to other words of the same book: compounds to their parts, and words with an ending or a helping
verb to the word without it. So one wrong link between two words of the same spelling spoils many others, and random samples do
not show it. [Its own review](20261231-carter-sinhala-review.md#origins-added-on-1-january-2027) says how the words were linked,
which lists found such errors, and what stays open.

Three things differ from the other sources here:

- **The links name who worked them out.** After the cited work, `Source` has `claude-opus-5-6`, the entry for this version of Claude
  in `cldf/sources.bib`. The links that the book states itself do not have it.
- **Learned Sanskrit words that CDIAL has only as the base of another** are `derived` from that base, and the note names the Sanskrit
  word: *hārita* 'lost', "Sanskrit hārita, derived from hārayati".
- **675 loans lead to a Tamil word** of the *Tamil Lexicon* or of DEDR (*nariyā* 'jackal' to *nari*), 76 more to the Sanskrit word that
  came through Tamil.

## Praharaj's Odia

Nine tenths of these words lead to other words of the same book: 38,793 expressions to the words that they are made of, 7,353 words
written together to their parts, and single words to the headword that they are formed from or are another form of.
[The source's own review](20261231-praharaj-odia-review.md#origins-added-on-2-january-2027) says how this was done, which errors the
checks found, and what stays open. Of the 39,693 loans from Sanskrit that this pass left, nearly all of them learned words
that CDIAL has no entry for, most lead to Macdonell's dictionary now: [their review](20270102-learned-words-review.md) covers 72,624 such words
of eight dictionaries.

## Words that only seemed to belong to no entry

While Jambu's own word families were collected (`data/cognate-sets/`), 371 words of many languages turned up that looked as if no entry of
CDIAL or DEDR had them, although another dictionary names an origin or the same word stands in an entry in another form. All of them
were judged. 272 have a link now, 59 of these as uncertain.
Nine got a link in their own dictionary in the meantime; for the others the origin did not convince, or a word family has them. The
largest groups:

| entry | words | |
|---|---:|---|
| 3197-2 *\*kīdr̥śaḍ-* | 27 | Gojri *kiṛo*, *kehṛā* 'who?, which?' |
| 12583 *śŕ̥ṅga* | 25 | Bhilali *siṅgaḍā* 'horns' |
| 8289 *púruṣa* | 16 | *purkhā* 'ancestor', a loan, as McGregor and Turner's Nepali dictionary say |
| 13337 *sādhú* | 14 | *sāhūkār* 'money-lender', formed from *sāhū* 'merchant' |
| 10191 *muṇḍa* | 14 | Bhili *munnī* 'girl' |
| 5949-2 *\*tīmana* | 11 | *tīan*, *tiunā* 'vegetables' |
| 10749a *rīḍhaka* | 10 | *rīṛh* 'spine' |
| 11184 *vaktrá* | 9 | Marwari *bāko* 'mouth', uncertain |

## *kahā̃* 'where?'

Turner's Nepali dictionary (p. 81) explains *kahā̃* as the stem of the pronoun *ko* 'who?' with the ending of
*yahā̃* 'here', *jahā̃* and *tyahā̃*. So it is `derived` from 2574 *ká* and no longer stands under 1605 *ihá* 'here'. The
same holds for *kahũ* 'somewhere', and for *jahā̃* (10391 *yá*), *tahā̃* (5612 *tá*) and *vahā̃* (972 *asáu*). This
gave a link to 53 words of the *Dictionary of Bhakti*, to three in the dictionaries of Turner and Sen, and to 141
words for 'where?' in 21 survey lists. Another 21, in seven lists whose tests compare every link with the built tables
(Bhatri, Bajjika, Kochila Tharu and the censuses of Bihar, Sikkim, Uttar Pradesh and the Tharu), follow right before
the next rebuild.
Five words stay under 1605, because older lists of the repository put them there by hand: *kahā̃* and *kahvā̃* of the
Rana, Dang and Chitwan Tharu, and Old Panjabi *kahāṁ*, *kaha*.

## Corrected links

- **The first version of this pass:** the verb *lekʰai* 'to consider' belongs to the noun 11108 *lēkʰya*, under which
  Turner lists verbs like it, and not to 11104 *lēkʰayati* 'writes' (10 words). *upāsana* 'worship' (7 words) stood under
  2317, which is 'exercise in archery', and belongs to 2318 *upāsā*. *saraki* 'to be moved aside' belongs to 13250-2
  *\*sarakkati*. The Kannada titles *gauḍa* and *gāvuṇḍa* in Sircar's glossary are no longer uncertain.
- **Sen's Bengali, 185 words.** The importer had matched Sen's etymon with a CDIAL headword of the same
  spelling but another meaning, or Sen's etymon differs from the entry in which Turner lists this very
  Bengali word. Turner's entry now has rank 1. Where the old link is really Sen's own etymon (94 words), it
  stays as rank 2 with the note "Sen's own etymon".
- *yaja-* 'to worship' (785.10) has lost its link to 10396 *\*yaja* 'cold'. CDIAL has no entry for it.
- **Maniku, 2 words:** *net* 'not, not existing' (7091 *nā́sti*, not 6906) and *moya* 'foolish' (10231-7;
  Maniku's comparison with *mōha* is rank 2).
- **Turner's Nepali, 2 words** in the importer's `editorial.csv`: *copalnu* 'to immerse' and *saubhāgya*
  'happiness'. A new run of that importer also takes over seven loans that the CDIAL table has gained since
  (*uchranu*, *cã̄d*, *tāwā*, *nipher*, *musuro*, *hirā*, *hori*).

## Checks

- Random samples of the finished links to the *Dictionary of Bhakti*: 180 inherited words, no clear error; 110
  loans, 2 or 3 doubtful; 70 compounds, 3 with a wrong part. After that every part of every compound was read
  again, which corrected about 50 of them.
- The rows for Macalister and Maniku were read completely before they were written, for Turner's Nepali all
  that rest on the comparison, for Sen the first 262 and the corrected ones.
- The links of pronouns, numerals and particles in the *Dictionary of Bhakti*, and all its loans whose
  consonants are those of a word that Turner lists as inherited in the Hindi area, were read once more
  against his articles. That changed the loan mark of about 370 words, such as *rīcʰa* 'bear' and *sīkʰa*
  'advice', which had been taken for loans because of the Sanskrit words that the book gives as their
  modern equivalents, and the entry of 39.
- The same word had come out as a loan in one form and as inherited in another (*loga*, *loganʰi*). All such
  groups were compared, and 239 words changed, so that only a sound in the form itself makes a difference.
- R. S. McGregor's *Oxford Hindi–English Dictionary* (1993) covers Braj, Awadhi and early Hindi and says of
  each word whether it is inherited or taken from Sanskrit. It has an article for about 20,500 of the 24,600
  words of the *Dictionary of Bhakti* that have a single origin. The places where the two disagree on the
  entry or on the loan mark were read: 226 words changed, mostly to loans, because they keep a final *ā*
  (*mālā*), a *k* (*bālaka*) or *ai* (*bairāga*), and 8 lost their link.
- All single links whose spelling is far from the headword were read once more. They are irregular forms
  such as participles.
- A full build with these rows and one without were compared: see the pull request.

## What is still open

- **Learned Sanskrit words without a CDIAL entry**, such as *nāyaka*, *muni*, *naraka* and *yogin*: Platts
  confirms about 1,600 of them in the *Dictionary of Bhakti* alone. They need entries of their own first.
- Words of Persian, Arabic and English origin keep the marks of their sources.
- Sixty-three Nepali words that Turner refers to another Nepali word which has no origin itself.
- A word that looks like an entry only in sound or only in meaning was left without a link.

The importers of Turner's Nepali, Raverty's Pashto and Singh's Panjabi write their sidecars themselves. They keep
the rows that were added for other words (`etymology_assignments.with_later_rows`).
