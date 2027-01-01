# Where the Burushaski words belong

Two reviewed tables say to which word of Berger's dictionary (1998) a word of the other Burushaski sources
belongs, what the compounds and derived words of that dictionary are made of, and where its loanwords come from.
`build_links.py` writes them into the etymology files of the ten sources
(`data/other/forms/etymologies/`) and stops when a word no longer has the form or meaning that the table
gives.

    python3 data/other/forms/raw_data/burushaski_links_2026/build_links.py --install

Berger's dictionary comes first because it has the most words, marks the dialects and has most of the remarks
on origin. Until the end of 2026 a word such as *buá* ‘cow’ stood in Jambu once for each source, without a link
between the five.

## `words.tsv`: 6,889 words

| Source | the same word | formed from one | compound or phrase |
|---|---:|---:|---:|
| Yoshioka 2012, Eastern Burushaski | 2,093 | 142 | 26 |
| survey of northern Pakistan (Backstrom 1992) | 1,524 | 22 | 45 |
| Biddulph 1880, Nager | 631 | 13 | 17 |
| Zoller 2023, words compared with Indo-Aryan | 532 | 14 | 3 |
| Munshi 2019 and 2006, Srinagar | 588 | 3 | 1 |
| Hindu Kush lists (Liljegren) | 203 | 28 | 155 |
| Sunny 2023, Yasin | 199 | 15 | 5 |
| Linguistic Survey of India (Grierson) | 122 | 6 | 53 |
| Bashir 2023, sources of Khowar words | 5 | – | – |
| Berger's own words | – | 305 | 139 |

| Column | Content |
|---|---|
| Word | the word's own key, or its address where its source gives none (the survey of 1992) |
| Dialect | the place or dialect, where the table needs it to tell two records apart |
| Kind | `variant`: the same word; `derived`: a form or expression made from it; `component`: a compound or phrase, whose parts stand in order |
| Berger, Berger_Form | keys and forms of `../berger_reading_2026/reading.csv`, joined by ` + ` |
| Status, Note | `uncertain` has its reason in `Note` |

**How it was made.** A program listed for each word the words of Berger's that are near it in form and
meaning, and Claude chose among them line by line. Words from Yasin lead to the Yasin form that Berger
cites, where there is one, and words from Srinagar and Biddulph's by preference to the Nager form. Yoshioka's headwords are bare roots, so they were compared without prefixes.
A word has no line when Berger lacks it. Those are mostly recent loans from Urdu and English and names of
places.

**Berger's own words.** The dictionary analyses 365 words as *a + b* and derives some 180 more from one other word. A
part that is a word of its own leads there; where there are homonyms, the small number in the second text
layer of the scan decides (*haġurċáp* ‘gusset under the armpit’ is *haġúr* ‘horse’ with *sap* ‘hoof’ and not
*sap* ‘feather grass’). Endings such as *-kuṣ* and parts that it marks with `?` or leaves open have no link:
*lúgbar* ‘refusing’ leads only to *bar* ‘word’. Words that have a number of Turner's keep that and have no
line. “Probably = X” and a question mark make a link uncertain; a bare “cf. X” or “belongs with X” makes none.

Number phrases of the Hindu Kush lists and the Linguistic Survey (*wálti-áltar-tha* ‘400’) are phrases in this sense too.
Before, each of them had been a “Proto-Burushaski” entry of its own.

## `loans.tsv`: 330 words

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

**Biddulph, 15 words** of Nager that Berger lacks: 14 lead to a Shina word and one to Persian. Five of the Shina words stand in
Biddulph's own Shina list (pp. xlix–lxiii). Those links are uncertain, because Burushaski and Shina share the
words and either can have them from the other.

The loans from Urdu, 853 of Berger's words, 17 of Sunny's, 83 of Munshi's and 8 of Biddulph's, are decided too and wait until Platts's
dictionary is in Jambu.

Loans never lead to an entry of Turner's. Jambu keeps the relation between Burushaski and Indo-Aryan words
as a comparison without direction (`burushaski_comparisons.py`).
