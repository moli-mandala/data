# Sunny's Burushaski dictionary of Yasin (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/sunny_yasin_2023/README.md); this is the review.

| | |
|---|---|
| Source | Quwat K. Sunny, *Burushaski Bárken: Burushaski Dictionary. Selected pages from a lexicon of the Yásin variant of Burushaski*, 2023, the letter B, 39 pages |
| Copy | [archive.org](https://archive.org/details/burushaski-barken-burushaski-dictionary), SHA-256 in `sunny-yasin-manifest.json` |
| Licence | CC BY-NC-ND 4.0, all rights reserved by the author; only facts about the words are taken, with meanings in our own wording and without examples |
| Citation key | `sunny2023burushaski` |
| Installed | `20270101-sunny-yasin.csv` (683 rows), `append_order` 210 |
| Left out | 13 of 697 lines: three names, nine sentences, one bare cross-reference. One word is printed twice |
| Origins | `raw_data/burushaski_links_2026/`, with the other Burushaski sources: 221 words of Berger's, 25 of Lorimer's, 80 loans |
| Profile | `conversion/sunny-yasin.txt`, new |
| Tests | `tests/test_sunny_yasin_2023.py` |

## Decisions to review

- **Short meanings.** The English definitions are long and partly in learner's English. Jambu has a short wording
  that agrees with the definition and with the Urdu beside it.
- **Forms and phrases as headwords.** The book gives plurals, verb forms and idioms entries of their own. 94 are
  linked to their word as forms, 153 as derived, 5 as compounds.
- **The acute is not stress.** It marks the short, open vowels ([ʌ ɪ ʊ ɔ]), so *bá* ‘millet’ is [bʌ]. It stays as
  printed, and in Berger's words the same sign is the accent: the two cannot be compared letter by letter.
- **Loans.** Sunny names a source for few words, so most of the 80 links are ours. 52 lead to Khowar words that have
  the same form and meaning and that Berger's dictionary lacks. 45 of the 80 are accepted, where the foreign word has
  a known origin elsewhere or Kalasha has it too; 35 are `uncertain`, each with its reason.
- **Opinions of the author.** Sunny takes some Kurdish and Balti words to come from Burushaski. The notes say so, and
  no link is made.

## Languages and dialects

All words are Burushaski with the dialect tag `sunny2023-yasin`, at the place of Berger's Yasin. No new language.

## Quality

Every page was typed from its image, since the text in the PDF is a poor OCR. Two whole pages (22 and 36, 40
headwords) and 20 rows drawn at random from the others (`sunny-yasin-sample.json`) were compared with the images a
second time: one noun class was missing and is added; no form, pronunciation, plural or meaning was wrong.
