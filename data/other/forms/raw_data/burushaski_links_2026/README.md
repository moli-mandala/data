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

## `words.tsv`: 10,202 words

| Source | the same word | formed from one | compound or phrase |
|---|---:|---:|---:|
| Yoshioka 2012, Eastern Burushaski | 2,093 | 142 | 26 |
| Lorimer 1962, Yasin | 1,904 | 171 | 107 |
| survey of northern Pakistan (Backstrom 1992) | 1,524 | 22 | 45 |
| Biddulph 1880, Nager | 631 | 13 | 17 |
| Zarubin 1927, Yasin | 544 | 10 | 5 |
| Hayward 1871, Hunza–Nager and Yasin | 505 | 7 | 29 |
| Zoller 2023, words compared with Indo-Aryan | 532 | 14 | 3 |
| Munshi 2019 and 2006, Srinagar | 592 | 3 | 1 |
| Hindu Kush lists (Liljegren) | 203 | 28 | 155 |
| Sunny 2023, Yasin | 226 | 15 | 5 |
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
has it, and otherwise has no line. Those without one are mostly recent loans from Urdu and English and names of places.

**Berger's own words.** The dictionary analyses 365 words as *a + b* and derives some 180 more from one other word. A
part that is a word of its own leads there; where there are homonyms, the small number in the second text
layer of the scan decides (*haġurċáp* ‘gusset under the armpit’ is *haġúr* ‘horse’ with *sap* ‘hoof’ and not
*sap* ‘feather grass’). Endings such as *-kuṣ* and parts that it marks with `?` or leaves open have no link:
*lúgbar* ‘refusing’ leads only to *bar* ‘word’. Words that have a number of Turner's keep that and have no
line. “Probably = X” and a question mark make a link uncertain; a bare “cf. X” or “belongs with X” makes none.

Number phrases of the Hindu Kush lists and the Linguistic Survey (*wálti-áltar-tha* ‘400’) are phrases in this sense too.
Before, each of them had been a “Proto-Burushaski” entry of its own.

## `second-look.tsv`: 243 words

The columns are those of `words.tsv`. When Lorimer's vocabulary was there to compare, Claude went once more through the words of the older
sources that had no link: 174 of Yoshioka's, 40 of the survey of 1992, 26 of Zoller's, two of Bashir's and one
of Grierson's now have one.

- The survey's Yasin words for ‘roof’ (*šoɬt*), ‘rope’ (*ṭɛˈṭɛ*), ‘rice’ (*grinč*), ‘all’ (*sʌo̥*) and ‘child’ (*ˈdulʌs*) are
  Lorimer's *šolt*, *ṭɛṭɛ*, *gri·nj*, *sʌf* and *duḻʌs* ‘boy’. Berger has none of them.
- Most of Yoshioka's are phrases and compounds of words that Berger has.

## `loans.tsv`: 988 words

`Donor_Source` cites the foreign word where it does not stand on the page of the loanword.

**Berger, 205 words.** The dictionary names a foreign source for 1,115 words. The table has those that are not from Urdu or Hindi, and those
whose Urdu word Platts's dictionary lacks. 186 lead to a source word, 35 of them to a word
that Jambu had; the others have a record in `data/other/params/20270101-burushaski-loan-donors.csv`, with a
meaning only where Berger gives one. 19 have none, and `Note` says why. 57 loans have no line because they
are formed in Burushaski from another loan and lead to that (*laṅgaríkuṣ* ‘work of a cook’ to *laṅgarí* ‘cook’).

- Where Berger writes “<” or “from”, that language is the source. A language that is only
  compared is not: Shina and Khowar have many of these words too, and who had them first is often open.
- Where the dictionary gives a chain, the word leads to the last language in it, such as Turkic for *śuqá*
  ‘choga’ and not Shina, Khowar or Urdu, which stand before it.

**Sunny, 65 words.** Sunny names a source for few words, so these links are ours unless the page says otherwise.
52 lead to a Khowar word, nearly always one of Bashir's (2023), because it has the same form and meaning and
Berger lacks it. The link is `uncertain` (33 words) when

- the Khowar word has no origin of its own, so that the loan can have gone the other way,
- or a sound or the meaning differs without a known reason, and `Note` says which.

Where the Khowar word is Persian or Indo-Aryan, or Kalasha has it too, the direction is clear.

**Munshi, 45 words** of Srinagar that Berger lacks. 20 lead to an English word, 19 to a Kashmiri and 5 to a Shina one.
Munshi names the source of most, and for 4 that Jambu lacks gives the Kashmiri word itself. Where the book leaves Urdu or
Kashmiri open, the form decides: *batek* ‘duck’ has the *k* of Kashmiri *batak*. Loans that Berger has too, such as *ġam*
‘sorrow’, lead to Berger's word.

**Biddulph, 15 words** of Nager that Berger lacks: 14 lead to a Shina word and one to Persian. Five of the Shina words stand only in
Biddulph's own Shina list (`../biddulph_hindukush_1880/`). Those links are uncertain, because Burushaski and Shina share the
words and either can have them from the other.

**Lorimer, 601 words** of Yasin that Berger lacks: 276 lead to a Khowar word, 253 to a Persian and 26 to a Shina one, 13 to
Arabic, 7 to English, 2 to Wakhi and one to Turkic. 23 have none, and `Note` says why.

- Lorimer writes “(Cp. Kho. …)” and “(Also in Kho.)” when Khowar has the word too, which does not say where it
  comes from. The rule is the one for Sunny: the link is `uncertain` (158 Khowar words and 17 Shina ones) unless the word has an origin of its own there or
  another neighbour has it too.
- A word that the book marks as Persian leads to the Persian word, also when Khowar passed it on. 191 words lead
  to 185 records with the page of Steingass's dictionary (1892), made before Jambu had that dictionary.

**Zarubin, 24 words** of Yasin that neither Berger nor Lorimer has: 17 lead to a Persian word, with the page in
Steingass, 6 to a Khowar one and one to Pashto. The book marks 87 words as loans, nearly always without saying from where;
68 of these lead to Berger's or Lorimer's word.

**Hayward, 31 words** that Berger lacks: 16 lead to a Shina word, 11 to a Persian one, 2 to Hindi or Urdu and 2 to Khowar.
The Persian ones and four others lead to a row of Steingass's dictionary, or of Biddulph's or Hayward's own list of the
neighbour, that no release has yet. For those `Donor` is the key of the row, and `build_links.py` works out its address.

**The survey of 1992, 2 words.** ‘Garlic’ in Yasin (*uẓ̌ˈnu*, *wʌẓ̌ˈnu*) is Khowar *ʋreẓnú*.

The loans from Urdu, 853 of Berger's words, 81 of Munshi's, 21 of Lorimer's, 15 of Sunny's and 8 of Biddulph's, are decided too
and wait until the rows of Platts's dictionary have their permanent addresses.

Loans never lead to an entry of Turner's. Jambu keeps the relation between Burushaski and Indo-Aryan words
as a comparison without direction (`burushaski_comparisons.py`).
