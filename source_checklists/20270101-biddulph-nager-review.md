# Biddulph's Burushaski of Nager (2027-01-01)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/biddulph_nager_1880/README.md); this is the review.

| | |
|---|---|
| Source | John Biddulph, *Tribes of the Hindoo Koosh*, Calcutta 1880, Appendix A, “Boorishki (Nager dialect)”, pp. iii–xxxix |
| Copy | [archive.org](https://archive.org/details/dli.pahar.0973), a scan of the reprint of 1971; SHA-256 of its machine-read text in `biddulph-nager-manifest.json` |
| Licence | public domain by age; Biddulph died in 1921. The preface of 1971 is not used |
| Citation key | `biddulph1880`; entry keys begin with `biddulph1880:nager:`, because the book has nine more vocabularies |
| Installed | `20270101-biddulph-nager.csv` (748 rows), `append_order` 204 |
| Origins | `raw_data/burushaski_links_2026/`, with the other Burushaski sources: 661 words of Berger's, 15 loans. 58 more words belong to another word of the list |
| Profile | `conversion/biddulph-nager.txt`, new |
| Tests | `tests/test_biddulph_1880.py` |

## Decisions to review

- **English spelling.** The forms are in Biddulph's spelling, and the profile turns *shùkoorùm* into *śukūrum*. His note on
  pronunciation decides what a letter means, not Berger's form. So *kh* is *x*, “much less guttural than in Persian”,
  also in the few words where Berger has *kh*, and dental consonants stand for retroflex ones, which Biddulph does not tell apart.
- **Genders.** Biddulph's masculine and feminine are the noun classes x and y for everything but people. The tags are his own
  (`m`, `f`).
- **Words from the grammar.** 79 words stand only in the sketch of grammar, its example sentences and the table of
  numerals. They have the page where they stand.
- **Meanings.** Biddulph has the noun and the adjective of two pairs the other way round from Berger (*imoskish* ‘anger’ and
  *imos* ‘angry’; *digásherkish* ‘pride’ and *digásher* ‘proud’). The rows follow Biddulph.
- **Words that Shina has too.** Five words lead to the same word in Biddulph's Shina list, as uncertain loans. Shina words
  that Jambu has already are the source where it has them.

## Two words in Zoller's list

Zoller (2023) quotes *tiṅgtoṅg* ‘thunder’ and *bubber* ‘equal’ from Biddulph. The first leads to Biddulph's word now. The
link of the second to Berger's *babár* is no longer uncertain, since *u* is Biddulph's letter for *a*.

## Languages and dialects

One new dialect, `dialect:Bur:biddulph1880-nager:Nager`. No new language.

## Quality

The pages were typed from the images and read against them a second time. The 20 rows drawn at random
(`biddulph-nager-sample.json`) were compared with their pages once more, and nothing was wrong. The genders agree with Berger's noun classes
in 73 of 78 words, which also speaks for the links.
