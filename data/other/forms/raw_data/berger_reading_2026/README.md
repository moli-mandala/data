# Berger, *Die Burushaski-Sprache von Hunza und Nager*, part III (1998): the December 2026 reading

Hermann Berger, *Die Burushaski-Sprache von Hunza und Nager. Teil III: Wörterbuch
Burushaski–Deutsch, Deutsch–Burushaski* (Wiesbaden: Harrassowitz, 1998). Citation keys
`berger-auto` (the dictionary) and `berger` (37 words that were entered by hand in 2022).

## Source and scope

- **Included:** the whole Burushaski–German dictionary, printed pp. 9–486, *a* to *záat*.
- **Not included:** the appendix of proper names, the German–Burushaski index, and the example
  sentences, proverbs, curses, greetings, interjections and text references inside the articles.
- **Fixed expressions** inside the articles are included: verb phrases (*bar ét-* ‘to speak’), compounds
  (*tike tisqán* ‘earthquake’) and set adverbials (*yaṭ gálći* ‘the next time’). The reading of December had only some
  of them. 2,835 more, with 312 second forms, were added in January 2027. Some 300 that stand in the brackets
  of a headword's meaning have no line of their own.
- The scan is not in this repository. The reading was made from its two text layers, which are in
  `../berger_2026/`: the OCR of August 2026 (`ocr-pages.jsonl.gz`) and the text that came with the
  file (`layout.jsonl.gz`). `manifest.json` has their checksums. No page image was at hand.

## Why a new reading

The rows of August and September 2026 were made by program. In the sample of September, 17 of 20
had a material error. German words stood as Burushaski forms (*bewachen*, *schrauben*), so did the
halves of words that are divided at a line end; ġ, ṭ, ḍ, ṅ and ṣ had often lost their marks; and the
meanings were machine translations. This package replaces those rows. `../berger_2026/` stays as the
record of how they were made, and `berger_cleanup.py --install` now refuses to run.

Claude read every article in both layers and translated the German meanings. The two layers fail in
different places, so one usually shows what the other lost: the OCR keeps the accents and most dots
but garbles the small italics of the remarks; the other layer keeps the labels and line ends but
prints ṣ as `~` or `f` and ṭ as `{` or `t`.

## Files

| file | what it is |
|---|---|
| `reading.csv` | the reading, 14,615 lines; **correct words here** |
| `import_source.py` | writes the source files, the redirects and the Hunza–Yasin sets from it |
| `retired.csv` | 2,810 former entries, the entry that each now leads to, and why |
| `former-sets.csv` | the 587 comparison sets of September with the word that headed each |
| `skipped.csv` | 2,250 pieces of the text that are no entry: 2,042 cross-references and 208 fragments |
| `sample-review.csv` | the last sample of 20 entries, compared with the text of the scan |
| `sample-expressions.csv` | the same for 40 of the expressions added in January 2027 |
| `manifest.json` | what was read, with checksums |

```sh
.venv/bin/python data/other/forms/raw_data/berger_reading_2026/import_source.py --install
```

writes `20260726-berger-auto.csv` (14,578 rows), `20220930-berger.csv` (37 rows, in the order they
always had), two files in `data/other/form_aliases/`, and the 1,198 sets of
`data/burushaski_cognates.csv`. Without `--install` nothing is written.
`--sample SEED` prints twenty entries beside the text of the scan.

## Lines of `reading.csv`

| `kind` | lines | what it is |
|---|---:|---|
| `entry` | 10,359 | headwords, and derived words and expressions with a meaning of their own |
| `variant` | 2,136 | second forms: another dialect, another spelling, a feminine |
| `yasin` | 1,957 | the Yasin form that Berger cites in brackets, *(ys. …)* |
| `plural` | 163 | plurals that Berger prints in full because they are irregular |

- `key` is the permanent name of the line. Words that the older rows had right in substance keep
  their old key; new ones are named by their place in the text. That of an expression added in January 2027 has
  the place of its line and `:phrase`.
- `of` names the word that a second form belongs to, `base` the word that an entry is derived from,
  `article` the article that an expression stands under.
- `dialects`: `HZ` Hunza, `NG` Nager, `YS` Yasin, `NH` the informant whom Berger calls NH. A word
  without a label is Hunza. *X, ng. -muċ* is a Hunza word with a Nager plural, *X ng. -muċ* a Nager
  word.
- `plural` has the ending as printed. `-` joins it to the word, `-̇` and `-̈` (one and two dots) and
  `-́` (accent) are Berger's signs for prefixes and endings that move the accent.
- `etymology` has Berger's remarks on origin in English, and the dictionary's analysis of compounds, such as
  `del + sugúuỵo`; a `?` in it is Berger's. `turner` is the number in Turner's dictionary that the article gives.
  `loan` is `yes` where the article derives the word from Urdu, Persian, Arabic, Turkic, English, Hindi,
  Panjabi or Sanskrit without a question mark, or writes "from" with Shina or Khowar. A bare
  comparison with Shina or Khowar gives no loan, since both languages also borrowed from Burushaski.
- `doubt` marks the 25 words whose accent or dots stay uncertain; they carry the tag `uncertain`.
- `authority` names an earlier work or a person that Berger has the word from.
- `pdf_page`, `page`, `column` and `top` say where the line stands on the scan and in the book.

## Checks

- Yoshioka's dictionary of Eastern Burushaski (2012) cites 1,444 of Berger's words. The letters of
  all of them agree with this reading, one after a correction (*raś* 'light'). Accents, length, nasal
  vowels and dots were compared only later, see the last point.
- The dictionary is in alphabetical order, with ġ after g, ś and ṣ after s, and ṭ after t. That shows
  the letter where both layers lost its mark, as they do with every ġ of a headword. The words that
  stood out of order were read again, and some 30 of them had a wrong g, ġ, t, ś or ċ.
- The 536 numbers of Turner's dictionary were compared with the headwords they lead to.
- Plurals were compared with those that Yoshioka cites from Berger, and long vowels, nasal vowels,
  accents, dots, Urdu and Persian source words and Yasin forms between the two layers. The
  disagreements were read one by one.
- Twelve samples were drawn while the reading was corrected; the first nine led to general
  corrections. In the last three, 60 entries, all meanings were right and one headword had a wrong
  letter (*páći* for *pác̣i* 'side', corrected). The last sample is in `sample-review.csv`.

- On 2027-01-01 the words of the other Burushaski sources were looked up in the reading
  (`../burushaski_links_2026/`). That showed 13 forms that it lacked, among them *bis* ‘fat’ and *hiṅ* ‘door’.
  It also led to a second look at Berger's remarks on compounds and derived words, and some 25 of them, misread from the small
  italics, were corrected.

- In January 2027 every added expression was compared letter by letter with both layers, signs before the verb
  included, and tied to the article that it stands in; some 180 of them were corrected. A random sample of 40, drawn after that,
  had no wrong form; one meaning was freer than the German and now follows it. *s*, *ś* and *ṣ* were then compared with both layers in
  all 4,110 words that have one of them, and with Yoshioka's spelling. That still corrected ten of the added expressions
  (*garúkuse basá* ‘spring festival’, *-úmuśo ót-* ‘to lie’) and seven older words.
- These comparisons corrected 30 older forms: *ṣũṹ ét-* ‘to blow (with bellows)’, which had stood as *ṣãã́ ét-*, *ayáś
  bukí*, *gíli*, *kíli* ‘nail’, *jooḍí*, *qṹqu* and *qṹũ man-́*, the postposition *-ċí*; *ṣ* for *ś* in *birjíṣ*,
  *biṣỵoóm*, *geéṣ*, *geéṣkiṣ* ‘saline’, *khaṣ* ‘leek’, *míndiṣ* and *baríṣ* ‘threshing’; *ś* for *s* in *giỵáaśiski*
  ‘childish’ and *ġuśók d-̇l-*; *ṭ* for *t* in *karénṭ*, *kaḍbáṭ* and *buṭáriṅ*; and the sign before the verb in
  *guḍúṅ*, *haháṅ* and *hiq -̈t-* and *uṣ* and *ṭhaṭhák -̇t-*. For *baríṣ* the scan leaves the last letter open;
  Sunny's Yasin *bariṣ* and the other words with this ending decide it. Seven kinds of apricot that are named after
  people have the capital letter of the book now (*Habíi j̣uú*).
- The English meanings of the older lines were compared with the German ones by pairs of words. Two were wrong:
  *bismán -̇t-* is ‘to circumcise’ and *tráa-aśaáto* ‘very weak’.
- All 14,615 forms were then compared once more with both layers at their place on the page, for letters that are
  missing or too many, and the 620 that neither layer has letter for letter were read one by one. That corrected 16 older
  forms and four of the added expressions: *ċhindíkuċ* ‘five days’, *baćpáanć* ‘childhood’, *aqhanaá ke*, *ċhináak man-́*,
  *báaṣqar*, *dáċo* ‘daily ration’, *qháo-yuúỵum*, *ĩĩ-ĩĩ- ét-*, *duniáat*, *duináate*, *duniáat-qayamáte*, *gan-giánum*,
  *iríganas*, *ṣamádal*, *ćimardóni*, *daġú-duġú ét-*; *turma-ċhindíkuċ* ‘fifteen days’, *bilíse kíli*, *míṭo wáśi-*,
  *śurúu-śurúuċum*.
- Yoshioka quotes the spelling of 567 of Berger's words where it differs from Yoshioka's own. Compared with every
  mark, these quotations corrected twelve more: *aíina* ‘mirror’, *geéltin*, *gaítin*, *gaíltin*, *dusták*, *hípare*,
  *maśúur*, *bulbũũlo*, *ćaqís -̇t-*, *ajíibu-ġaríip*, *thíãũ ét-* and *ċhir -̇t-*. Where both layers contradict a quotation,
  the layers decide (*píis*, which Yoshioka quotes as *píiś*).

## What is still uncertain

- The first lines of the articles *bis* and *hiṅ* (pp. 55 and 199) are missing in both layers. The two headwords rest on Yoshioka's
  citations from Berger and on the rest of the article.

- 123 headwords have ṭ in the OCR where the other layer has a plain *t*, which it prints for either.
- *ś* and *ṣ* look alike in the OCR. Where the other layer does not settle it, the reading follows
  the same root or ending elsewhere in the dictionary.
- Some Shina, Khowar and Wakhi words in the smallest italics could not be read and are left out.
