# Where the Burushaski words belong

Three reviewed tables say to which word of Berger's dictionary (1998) a word of the other Burushaski sources
belongs, what the compounds and derived words of that dictionary are made of, and where the loanwords come from.
`build_links.py` writes them into the etymology files of the thirteen sources
(`data/other/forms/etymologies/`) and stops when a word no longer has the form or meaning that the table
gives.

    python3 data/other/forms/raw_data/burushaski_links_2026/build_links.py --install

Berger's dictionary comes first because it has the most words, marks the dialects and has most of the remarks
on origin. Until the end of 2026 a word such as *buá* ‘cow’ stood in Jambu once for each source, without a link
between the five.

The links were worked out by Claude Opus 5.6. Those of the new sources (Sunny, Munshi, Biddulph, Lorimer, Zarubin, Hayward)
and of the second look name it in their `Source` as `claude-opus-5-6`; those of the first round are older than that rule.

## `words.tsv`: 10,077 words

| Source | the same word | formed from one | compound or phrase |
|---|---:|---:|---:|
| Yoshioka 2012, Eastern Burushaski | 2,079 | 77 | 9 |
| Lorimer 1962, Yasin | 1,929 | 169 | 85 |
| survey of northern Pakistan (Backstrom 1992) | 1,524 | 14 | 38 |
| Biddulph 1880, Nager | 634 | 13 | 14 |
| Munshi 2019 and 2006, Srinagar | 595 | 1 | 1 |
| Zarubin 1927, Yasin | 544 | 10 | 5 |
| Zoller 2023, words compared with Indo-Aryan | 529 | 4 | – |
| Hayward 1871, Hunza–Nager and Yasin | 511 | 6 | 24 |
| Sunny 2023, Yasin | 229 | 12 | 5 |
| Hindu Kush lists (Liljegren) | 203 | 28 | 155 |
| Linguistic Survey of India (Grierson) | 122 | 6 | 53 |
| Bashir 2023, sources of Khowar words | 5 | – | – |
| Berger's own words | – | 305 | 139 |

| Column | Content |
|---|---|
| Word | the word's own key, or its address where its source gives none (the survey of 1992) |
| Dialect | the place or dialect, where the table needs it to tell two records apart |
| Kind | `variant`: the same word; `derived`: a form or expression made from it; `component`: a compound or phrase, whose parts stand in order |
| Berger, Berger_Form | keys and forms of `../berger_reading_2026/reading.csv`, or of another source where Berger lacks the word, joined by ` + ` |
| Status, Note | `uncertain` has its reason in `Note` |

**How it was made.** A program listed for each word the words of Berger's that are near it in form and
meaning, and Claude chose among them line by line. Words from Yasin lead to the Yasin form that Berger
cites, where there is one, and words from Srinagar and Biddulph's by preference to the Nager form. The two columns of
Hayward's table mix the dialects, so each leads to the form of its own dialect where that fits, and otherwise to the other.
Yoshioka's headwords are bare roots, so they were compared without prefixes.
A word that Berger lacks leads to the same word in Lorimer's Yasin vocabulary or in one of the other sources, if one of them
has it, or to the foreign word that it was borrowed from (`loans.tsv`). Those with no line at all are mostly names of
places and people and words without a match.

**Berger's fixed expressions** (*bar ét-* ‘to speak’) came into the table in January 2027. 190 words of the other
lists lead to one of them now; most of these had led to the parts of the expression or to its first word alone.

**Berger's own words.** The dictionary analyses 365 words as *a + b* and derives some 180 more from one other word. A
part that is a word of its own leads there; where there are homonyms, the small number in the second text
layer of the scan decides (*haġurċáp* ‘gusset under the armpit’ is *haġúr* ‘horse’ with *sap* ‘hoof’ and not
*sap* ‘feather grass’). Endings such as *-kuṣ* and parts that it marks with `?` or leaves open have no link:
*lúgbar* ‘refusing’ leads only to *bar* ‘word’. Words that have a number of Turner's keep that and have no
line. “Probably = X” and a question mark make a link uncertain; a bare “cf. X” or “belongs with X” makes none.

Number phrases of the Hindu Kush lists and the Linguistic Survey (*wálti-áltar-tha* ‘400’) are phrases in this sense too.
Before, each of them had been a “Proto-Burushaski” entry of its own.

## `second-look.tsv`: 493 words

The columns are those of `words.tsv`. Claude went through the words of the older sources again, once when Lorimer's vocabulary
was there to compare and once when Berger's fixed expressions were. The lines that were added or changed then stand
here: 387 of Yoshioka's, 61 of the survey of 1992, 42 of Zoller's, two of Bashir's and one of Grierson's.

- The survey's Yasin words for ‘roof’ (*šoɬt*), ‘rope’ (*ṭɛˈṭɛ*), ‘rice’ (*grinč*), ‘all’ (*sʌo̥*) and ‘child’ (*ˈdulʌs*) are
  Lorimer's *šolt*, *ṭɛṭɛ*, *gri·nj*, *sʌf* and *duḻʌs* ‘boy’. Berger has none of them.
- Most of Yoshioka's are phrases and compounds of words that Berger has.

## `loans.tsv`: 2,344 words

| Source | Urdu, Hindi | Persian, Arabic | Khowar | Shina | English | other | none |
|---|---:|---:|---:|---:|---:|---:|---:|
| Berger | 865 | 33 | – | 7 | 68 | 66 | 19 |
| Lorimer | 21 | 266 | 276 | 26 | 7 | 3 | 23 |
| Yoshioka | 248 | 12 | – | 3 | 54 | 2 | – |
| Munshi | 81 | – | – | 5 | 20 | 19 | 1 |
| Sunny | 15 | 6 | 52 | – | 3 | 4 | – |
| survey of 1992 | 58 | – | 3 | – | – | – | – |
| Hayward | 2 | 11 | 2 | 16 | – | – | – |
| Zarubin | – | 17 | 6 | – | – | 1 | – |
| Biddulph | 8 | 1 | – | 14 | – | – | – |

A loan leads to the foreign word itself: for Urdu to the row in Platts's dictionary (1884), for Persian to the one in
Steingass's (1892), for Khowar mostly to Bashir's (2023). No release has those two dictionaries yet, nor McGregor's Hindi one and
Biddulph's and Hayward's lists of the neighbours. For their words `Donor` is the key of the row, and `build_links.py`
works out its address, which holds as long as no row is put in or taken out above it before the next rebuild. Where no
source has the word, it has a record in `data/other/params/20270101-burushaski-loan-donors.csv`, 239 in all. The file has
eight more, to which only words of other languages lead (`KEPT` in the script).
`Donor_Source` cites the foreign word where it does not stand on the page of the loanword. 294 links are `uncertain`, with
the reason in `Note`. All of them name the version of Claude in their `Source`.

**Berger, 1,058 words.** The dictionary names a foreign source for 1,115 words. 1,039 lead to it, and for 19 `Note` says why
they do not. The other 57 have no line because they are formed in Burushaski from another loan and lead to that
(*laṅgaríkuṣ* ‘work of a cook’ to *laṅgarí* ‘cook’).

- Where Berger writes “<” or “from”, that language is the source. A language that is only
  compared is not: Shina and Khowar have many of these words too, and who had them first is often open.
- Where the dictionary gives a chain, the word leads to the last language in it, such as Turkic for *śuqá*
  ‘choga’ and not Shina, Khowar or Urdu, which stand before it.

**Yoshioka, 319 words.** Yoshioka names the source of 246 of them, nearly always an Urdu or English word.

**Sunny, 80 words.** Sunny names a source for few words, so these links are ours unless the page says otherwise.
52 lead to a Khowar word, nearly always one of Bashir's (2023), because it has the same form and meaning and
Berger lacks it. The link is `uncertain` (35 words) when

- the Khowar word has no origin of its own, so that the loan can have gone the other way,
- or a sound or the meaning differs without a known reason, and `Note` says which.

Where the Khowar word is Persian or Indo-Aryan, or Kalasha has it too, the direction is clear.

**Munshi, 126 words** of Srinagar that Berger lacks. 81 lead to an Urdu word, 20 to an English, 19 to a Kashmiri and 5 to a Shina
one. Munshi names the source of most, and for 4 that Jambu lacks gives the Kashmiri word itself. Where the book leaves Urdu or
Kashmiri open, the form decides: *batek* ‘duck’ has the *k* of Kashmiri *batak*. Loans that Berger has too, such as *ġam*
‘sorrow’, lead to Berger's word.

**Biddulph, 23 words** of Nager that Berger lacks: 14 lead to a Shina word, 8 to an Urdu and one to a Persian one. Five of the Shina words stand only in
Biddulph's own Shina list (`../biddulph_hindukush_1880/`). Those links are uncertain, because Burushaski and Shina share the
words and either can have them from the other.

**Lorimer, 622 words** of Yasin that Berger lacks: 276 lead to a Khowar word, 253 to a Persian, 26 to a Shina and 21 to an Urdu one, 13 to
Arabic, 7 to English, 2 to Wakhi and one to Turkic. 23 have none, and `Note` says why.

- Lorimer writes “(Cp. Kho. …)” and “(Also in Kho.)” when Khowar has the word too, which does not say where it
  comes from. The rule is the one for Sunny: the link is `uncertain` (158 Khowar words and 17 Shina ones) unless the word has an origin of its own there or
  another neighbour has it too.
- A word that the book marks as Persian leads to the Persian word, also when Khowar passed it on.

**Zarubin, 24 words** of Yasin that neither Berger nor Lorimer has: 17 lead to a Persian word, 6 to a Khowar one and one to
Pashto. The book marks 87 words as loans, nearly always without saying from where;
68 of these lead to Berger's or Lorimer's word.

**Hayward, 31 words** that Berger lacks: 16 lead to a Shina word, 11 to a Persian one, 2 to Hindi or Urdu and 2 to Khowar.

**The survey of 1992, 61 words.** In Yasin ‘garlic’ (*uẓ̌ˈnu*, *wʌẓ̌ˈnu*) is Khowar *ʋreẓnú* and ‘eggplant’ (*pʌṭigɑn*) Khowar
*paṭingán*. The other 58 are plain Urdu words: ‘mango’, ‘potato’, ‘banana’, ‘groundnut’, ‘cauliflower’, ‘cabbage’,
‘hammer’. An old linking had given them the numbers of Turner's entries, so that each headed a “Proto-Burushaski” entry.
Those numbers are gone from `20230416-northern.csv`, and the old addresses lead to the words
(`data/other/form_aliases/20270102-burushaski-same-words.csv`).

Loans never lead to an entry of Turner's. Jambu keeps the relation between Burushaski and Indo-Aryan words
as a comparison without direction (`burushaski_comparisons.py`).

## Words that Turner quotes

Turner's dictionary quotes Burushaski words, and words of the survey of 1992 have the numbers of Turner's entries. Where
Berger has the same word in another spelling or under another number, `data/burushaski-same-words.csv` names it, and
`burushaski_comparisons.py` puts both into one entry (*gūr* and *gur* ‘wheat’).
