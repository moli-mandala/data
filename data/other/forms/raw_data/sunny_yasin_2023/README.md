# Quwat K. Sunny's Burushaski dictionary of Yasin (2023)

*Burushaski Bárken: Burushaski Dictionary. Selected pages from a lexicon of the Yásin variant of Burushaski*,
39 pages, free at [archive.org](https://archive.org/details/burushaski-barken-burushaski-dictionary). It has
only the letter B, in two columns: headword, plural, Urdu spelling, pronunciation in IPA, word class, English
and Urdu meanings, examples, and cross-references. It is the first dictionary of Yasin Burushaski in Jambu
that a speaker from there wrote.

`words.tsv` has a line for each headword. Correct a reading there and run

    python3 data/other/forms/raw_data/sunny_yasin_2023/import_source.py --install

The script writes the CSV, `sunny-yasin-audit.jsonl` with every line, `sunny-yasin-manifest.json` with the
checksums and `sunny-yasin-sample.json` with 20 rows drawn at random. It needs neither the network nor the PDF.

**Rights.** The author reserves all rights and publishes the PDF under CC BY-NC-ND 4.0. Neither the PDF nor
its text is here. The table holds facts about the words: form, pronunciation, plural, class, the meaning in a
short wording of our own, cross-references and remarks on origin. Examples and Urdu are left out.

## What is in

696 headwords give 697 lines, since *18.13* prints two forms as one, and 683 rows. 13 lines are left out with
their reason: three names, nine sentences and one bare cross-reference. *biṣ* stands twice with the same
meaning and is one row.

`Kind` says what a word is to another word of the dictionary:

| Kind | Lines | Example |
|---|---:|---|
| `word` | 425 | *bun* ‘boulder’ |
| `derived` | 153 | *bepahar* ‘male yak’ from *bépa* ‘yak’ |
| `form` | 94 | *bunjo*, plural of *bun* |
| `variant` | 7 | *bumki*, a dialect form of *boónki* ‘original’ |
| `component` | 5 | *bebarʰkat* ‘unblessed’ from *be* ‘without’ and *barʰkat* ‘blessing’ |

The book has forms and phrases as headwords of their own; the kinds are ours, from its cross-references and
meanings.

## Reading and spelling

The text that the PDF carries is a poor OCR, so all pages were typed from the page images. Pages 22 and 36,
with 40 headwords, were compared with the images once more afterwards: one noun class was missing (*bumbáll
ten*, class x), and nothing else was wrong.

Sunny's letters are Berger's, with three differences (`conversion/sunny-yasin.txt`):

- *ll* is the dark l, as in *ballooṣ* [baɫoːʂ], and becomes *ḷ*; a plain *l* is clear.
- *lʰ* and *rʰ* are voiceless, and stay so (*barʰkat* [bar̥kat]).
- The acute on a single vowel marks a short, open one ([ʌ ɪ ʊ ɔ]), not stress. It is kept as it is printed.

The pronunciation stands beside each word. In four entries the book contradicts itself (*búll ulle*, *bullaskin*,
*burbur ġaayum* and *bariṅkiś*); the headword stands as printed, with a note.

## Origins

Sunny names a foreign source for some 20 words, such as “BUR ← ENG”, and takes some words of Kurdish and Balti
to come from Burushaski, which the notes give as the author's opinion.

569 of the 683 rows have a link:

- 221 lead to the word of Berger's dictionary that they are, or are made of, by preference to the Yasin form
  that it cites, and 25 to a word of Lorimer's Yasin vocabulary (1962) that Berger lacks. The table is [`../burushaski_links_2026/words.tsv`](../burushaski_links_2026/README.md).
- 258 lead to another word of this dictionary, as `Kind` and `Of` say.
- 65 are loans (`../burushaski_links_2026/loans.tsv`), 52 of them from Khowar, the language of the neighbours to
  the west: *brán* ‘ram’ from *bran*, *beex* ‘root’ from *bex*. Bashir's Khowar words (2023) show most of them;
  Berger's dictionary, which is mainly about Hunza and Nager, lacks them. Where the Khowar word has no
  origin of its own, it can be the other way round, and the link is `uncertain` (33).

15 more are loans from Urdu, such as *bathaar* ‘worse’ from *badtar*, and wait until Platts's dictionary is in
Jambu. The rest, 99 words, have no origin yet; most of them name sounds, gestures, plants and
things of the house.
