# Biddulph's nine other vocabularies (2027-01-02)

`SOURCE_INGESTION_CHECKLIST.md` was followed, with its addendum for dictionaries. Details are in the
[package README](../data/other/forms/raw_data/biddulph_hindukush_1880/README.md); this is the review.

| | |
|---|---|
| Source | John Biddulph, *Tribes of the Hindoo Koosh*, Calcutta 1880, Appendices B–J, pp. xl–clxix: Shina, Chilisso, Torwali, Kalami, Gowro, Gawar-Bati, Khowar, Kati, Yidgha |
| Copy | [archive.org](https://archive.org/details/dli.pahar.0973), the scan that Appendix A (Burushaski) came from |
| Licence | public domain by age; Biddulph died in 1921. The preface of 1971 is not used |
| Citation key | `biddulph1880`, as for Appendix A; entry keys begin with `biddulph1880:shina:`, `biddulph1880:khowar:` and so on |
| Installed | `20270101-biddulph-hindukush.csv` (3,944 rows), `append_order` 217 |
| Origins | `raw_data/biddulph_hindukush_1880/links.tsv`: 3,149 words have an origin, 288 more belong to another word of their list, 507 stay open |
| Profiles | `conversion/biddulph-shina.txt`, `biddulph-torwali.txt` and `biddulph-khowar.txt`, new |
| Tests | `tests/test_biddulph_1880_vocabularies.py` |

## Decisions to review

- **English spelling.** As in the Burushaski list, the profiles turn Biddulph's spelling into Jambu's. What *kh* and *gh*
  stand for was decided language by language, from newer lists of the same words: *x* and *ɣ* in Khowar, Kati, Yidgha,
  Torwali and Kalami, *kʰ* and *gʰ* in the others, apart from a few loans. Retroflex consonants look like dental
  ones, because Biddulph does not tell them apart.
- **Names.** “Bushkarik” is Kalami, “Narisati” Gawar-Bati, “Bushgali” Kati and “Chiliss” Chilisso. The Shina list is the dialect of
  Gilgit, as the book says.
- **Two words or one.** The lists go by English headwords. A form that stands under several is one row with all its
  meanings when these can belong to one word (*to beat; to strike*), and two rows when they cannot.
- **Kati.** The words go below the same entries as Strand's Katë words. Whether they are inherited or borrowed is
  left to `nuristani_origins.py`, which decides it for all sources together.
- **Yidgha.** The older Yidgha and Munji lists in Jambu have no origins. Only the verbs of Cheung (2007) led the way, so
  the nouns were compared with the Proto-Indo-Iranian and Proto-Iranian entries directly.
- **Loans between neighbours.** Shina, Burushaski, Khowar and the languages around them share words of which nobody knows who had them
  first. Such links are `uncertain`, and words without any entry wait for a cognate set of their own.
- **Words that Turner quotes.** 45 words of these lists stand in Turner's dictionary with Biddulph's name. They keep
  the entry, and the doubt, that Turner gives them.

## Effect on the Burushaski list

Five words of Appendix A were loans from a record “Shina” that only repeated this book. They lead to the Shina rows now,
and `20270101-burushaski-loan-donors.csv` has lost those records.

## Languages and dialects

One new dialect, `dialect:Sh:biddulph1880-gilgit:Gilgit`. No new language.

## Quality

The pages were typed from the images and read against them a second time at full size. The 20 rows drawn at random
(`biddulph-hindukush-sample.json`) were compared with their pages once more, and nothing was wrong. All links were
compared with the words that Turner quotes from these languages; some 25 that had gone to a neighbouring entry, such
as Gawar-Bati *wâsh* ‘rain’ to *vārṣá* in place of *varṣá*, follow Turner now.
