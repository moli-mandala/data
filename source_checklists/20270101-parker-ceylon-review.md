# Parker's words of the Vedda and of Sinhalese hunters (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for survey wordlists. Details are in the
[package README](../data/other/forms/raw_data/parker_ceylon_1909/README.md); this is the review.

| | |
|---|---|
| Source | Henry Parker, *Ancient Ceylon*, London: Luzac, 1909, “The Vaedi and Kaele-basa Vocabularies”, table on pp. 125–132 |
| Copy | [archive.org](https://archive.org/details/ancientceylonacc00park), SHA-256 of its machine-read text in `parker-ceylon-manifest.json` |
| Licence | public domain |
| Citation key | `parker1909ceylon` |
| Installed | `20270101-parker-ceylon.csv` (395 rows: 236 Vedda, 159 Sinhala), `append_order` 203 |
| Origins | `etymologies/20270101-parker-ceylon.csv`: 301 words, 59 of them uncertain; 27 more words belong to another word of the list |
| Profile | `conversion/parker-ceylon.txt`, new |
| Tests | `tests/test_parker_1909.py` |

## Decisions to review

- **The hunters' language is Sinhala.** Parker's “Kaele-basa” is what Sinhalese of the Kandyan country and the Vanni say in the
  forest, with ordinary Sinhala words in hidden senses. It is a dialect of Sinhala in Jambu (`Kaele-basa`), not
  of Vedda. Its point on the map is approximate.
- **Hidden senses.** The meaning of a row is the hunters' (*uyangowwā* ‘bear’), and the link names the ordinary one (‘gardener’).
  The link is a `variant`, because it is the same word of the same language.
- **Uncertain origins.** 59 words have an origin that fits in form but not surely in sense, or that explains only
  a part of the word. Each has a note. 67 words have none.
- **Words from Nevill.** 181 words are marked *N* by Parker and have the note “From Nevill.”

## The two older Vedda lists

With Parker's words the lists of the Seligmanns (1911) and of de Silva (1972) were gone through again, beside the
etymological commentary of 1911.

| | words | linked before | linked now | of these uncertain |
|---|---:|---:|---:|---:|
| Seligmann | 502 | 243 | 406 | 98 |
| de Silva | 514 | 280 | 357 | 33 |

- One link was wrong: *oya* ‘river’ led to Sinhala *oya* ‘that’ instead of *oya* ‘stream’.
- *keri* in *kerigona* ‘sambar’, *keriwandura* ‘langur’ and others is the Vedda word for ‘black’, as in *keria* ‘bear’, so these are
  compounds now.
- A Vedda word without a Sinhala origin leads to the same word in another list, first to the Seligmanns'.

## Languages and dialects

One new dialect, `dialect:Si:parker1909-kaelebasa:Kaele-basa`. No new language.

## Quality

The table was typed from the page images and then read against them a second time. The 20 rows drawn at random
(`parker-ceylon-sample.json`) agree with their pages.
