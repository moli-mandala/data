# Lorimer's Burushaski of Yasin (1962)

D. L. R. Lorimer, *Werchikwar–English Vocabulary (With a few Werchikwar Texts)*, Instituttet for Sammenlignende
Kulturforskning, Serie B, 51 (Oslo: Norwegian Universities Press, 1962;
[scan](https://archive.org/details/werchikwar-english-vocubalry)). Werchikwar is the Burushaski of Yasin.

It is the largest word list of that dialect. Berger's dictionary (1998) is mainly about Hunza and Nager and has a Yasin
form beside some of its words; nearly a third of Lorimer's words are not in it at all.

- Most words come from Muslim, son of Bal, of Nazbar in Yasin, and were written down at Aliabad in Hunza from May to
  July 1935.
- Others come from Shahzada Yusuf (“S.Y.”) of Sumal, a speaker of Khowar from the family that ruled Yasin, who filled some 1,900 slips,
  four fifths of them with words that begin with *a-* to *j-*. Lorimer suspects that some were taken over from the Hunza
  vocabulary of 1938. The note of a row says when a word (328 rows) or a sense rests on S.Y. alone.

`words.tsv` has a line for each form. Correct a reading there and run

    python3 data/other/forms/raw_data/lorimer_yasin_1962/import_source.py --install

The script writes the CSV, `lorimer-yasin-audit.jsonl` with every line, `lorimer-yasin-manifest.json` with the checksums
and `lorimer-yasin-sample.json` with 20 rows drawn at random. It needs neither the network nor the scan.

**Rights.** The Institute holds the copyright. Neither the scan nor its text is here. The table holds facts about the words:
form, plural, noun class, the meaning in a short wording of our own, and remarks on origin. Example
sentences and texts are left out.

## Rows

3,665 rows: 3,224 words and 441 further forms that the book gives beside a headword.

| Kind | Lines | |
|---|---:|---|
| `word` | 3,134 | |
| `variant` | 468 | a further form of a headword (441), or an entry that only refers to another (27) |
| `derived` | 62 | formed from another word of the list |
| `compound` | 1 | two words of the list |

- They come from the vocabulary, pp. 1–260, its supplement, pp. 261–263, the words “current in Yasin” on pp. 263–266, the
  numerals on pp. 270–272, and one from the index, p. 370. On pp. 263–266 only the words marked “W.” are Werchikwar; the others may be Khowar
  and are left out.
- A verb stands under the base of its past, as in the book, and the base of the present is in the note.
- Nouns have Lorimer's classes: `h`, `hm` and `hf` for people, `x` and `y` for the rest. The ending of the plural is in the note.
- A word that needs a prefix has a hyphen in front. What the book supplies in brackets stands without them, and `Printed` has the
  headword as it is in the book.

Left out are the proper names (pp. 266–270), the tables of verbs (pp. 273–279), the texts and the remarks on them, and sentences.

## Reading and spelling

The scan has no text. Each entry was typed from the images and read a second time, in enlarged pictures and against
the book's English index, which is in effect a second print of nearly every word. About one entry in ten changed then, nearly always
in *u* and *ʊ*, *e* and *ɛ* or a mark under a letter, which look alike at the resolution of the scan. On 14 left-hand pages the edge of the column is cut off; the
missing first letters follow from the alphabetical order, and the note says so.

`conversion/lorimer-yasin.txt` turns Lorimer's letters into Jambu's, and the column `Original` keeps the print:

| Lorimer | Jambu |
|---|---|
| ʌ, ə, a, æ | a |
| ɛ, e; ɪ, i; ʊ, u; o̱, o | e; i; u; o |
| a vowel with · | the long vowel |
| č, č̣, ts | c, ʦ̣, ʦ |
| š, ṣ̌, ž, ẓ̌ | ś, ṣ, ź, ẓ |
| ḻ, γ, w | ḷ, ɣ, v |
| čh, č̣h, kh, ph, th, ṭh, ts.h | cʰ, ʦ̣ʰ, kʰ, pʰ, tʰ, ṭʰ, ʦʰ |

Lorimer thinks that the *l* of the numerals with *-alt-* is probably *ḻ* (p. 272). The rows have *l*, as printed.

## Origins

| | words |
|---|---:|
| the same word as one of Berger's | 1,895 |
| formed from one or more of Berger's | 273 |
| related to another word of the vocabulary or of the other Burushaski sources | 101 |
| borrowed, and the foreign word is known | 580 |
| borrowed, but the foreign word is not in Jambu or not known | 23 |
| from Urdu; they wait for Platts's dictionary | 21 |
| without an origin | 331 |

The links are in [`../burushaski_links_2026/`](../burushaski_links_2026/README.md), and the relations within the list under `Kind` and `Of` in
`words.tsv`. Yasin words lead to the Yasin form that Berger cites, where there is one.

Lorimer's remarks on origin stand in the `Etymology` field of 1,063 rows. “(Cp. Kho. …)” and “(Also in Kho.)” say
that Khowar has the word too, and not that it comes from there; “Prs.” and “Ar. Prs.” name the source. In the entries
of S.Y. “H.” is often only a translation.

The 331 words without an origin, such as *šolt* ‘roof’ and *be·i* ‘dry’, are mostly those that only Yasin has. Some older
lists have them too and lead here now.

On p. 342 Lorimer lists differences between Yasin and Hunza that matter for the history of the sounds: *m-* in Yasin for *b-* in Hunza
(*mičil* : *biči·l* ‘pomegranate’, *tʌmʌŋ* : *tʌbʌŋ* ‘bridle’), and *d-* for *g-* in some words of both.
