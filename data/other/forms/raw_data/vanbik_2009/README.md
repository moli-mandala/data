# VanBik 2009, *Proto-Kuki-Chin*

Kenneth VanBik, *Proto-Kuki-Chin: A Reconstructed Ancestor of the Kuki-Chin Languages*, STEDT Monograph 8, University of California, Berkeley 2009, xxvii + 598 pages, ISBN 0-944613-47-0, <https://stedt.berkeley.edu/pubs_and_prods/STEDT_Monograph8_Proto-Kuki-Chin.pdf>.

The book compares fifteen Kuki-Chin languages of Myanmar, India and Bangladesh. Chapter 4 has 1,358 numbered cognate sets. Each one is an entry here, headed by VanBik's reconstruction, with the words that he cites for it. All rights in the book are reserved. What is taken over are facts: cited forms and their meanings, which set a word belongs to, tones and page numbers. The PDF is not in the repository.

```sh
uv run python data/other/forms/raw_data/vanbik_2009/read_book.py STEDT_Monograph8_Proto-Kuki-Chin.pdf   # PDF -> tables, half a minute
uv run python data/other/forms/raw_data/vanbik_2009/build.py --install                                  # tables -> source files
uv run python data/other/forms/raw_data/vanbik_2009/build.py                                            # are the source files up to date?
```

The PDF read here has 626 pages and the SHA-256 `fb1ddf78261db19c5cb2e2698242939b2f952d390b2a3961b3b867b939598406`. Printed page 1 is its page 29. Its text layer is complete, so nothing was read by OCR.

## What is in

| | Number |
|---|---:|
| Sets (chapter 4, pp. 65–313) | 1,358 |
| of Proto-Kuki-Chin (PKC) | 1,166 |
| of Proto-Central-Chin (PCC), Proto-Northern-Chin (PNC) | 130, 57 |
| of Proto-Peripheral-Chin (PPC), Proto-Southern-Plains-Chin (PSPC) | 3, 2 |
| Reconstructed forms, with verb stems and allofams | 1,768 |
| Words | 6,837 |
| Forms of these words, with verb stems and variants | 8,401 |
| Sets with tones (chapter 6, pp. 451–516) | 497 |

| Language | Words | Where the book has them from |
|---|---:|---|
| Hakha Lai | 1,181 | the author, a speaker |
| Mizo | 976 | Lorrain 1940, unless the book says otherwise |
| Tedim | 749 | Bhaskararao 1996 |
| Thado Kuki | 732 | a field methods class in Berkeley with Thien Haokip |
| Falam Lai | 726 | Milan Za |
| Mara | 550 | Lorrain 1951, with tones from Ngo Co Le |
| Paite | 466 | Kamkhenthang |
| Sizang | 424 | Naylor 1925, Stern |
| Mindat Cho | 414 | Jordan 1969 |
| Khumi (Bangladesh) | 367 | David Peterson |
| Asho | 217 | Joorman 1906, Houghton 1892 |
| Daai | 31 | Hartmann-So |
| Kaang, Matu, Pangkhua | 2, 1, 1 | Khoi Lam Thang 2001 and others |

Left out are the 136 headings without a number, which only point to another set, and the remarks below 630 of the sets. Those compare Written Burmese, Lahu, Tibetan, Proto-Tibeto-Burman and the Proto-Chin of Khoi Lam Thang 2001, or name words that VanBik does not count as cognates. Only four of them are used, which say that a set may be borrowed from Burmese (nos. 225, 284, 489, 1012). The correspondences and sound changes of chapters 4 and 5 and of the appendices are not in this source either.

## Tables

- `sets.csv`: one row for each set, with its page, level and heading as printed.
- `proto-forms.csv`: every form of the headings. `Relation` is the sign before it, `,` between the stems of a verb and `⪤` between allofams. Thirteen headings leave out what two forms share (*ʔaar-θii ⪤ *-sii*); `read_book.py` writes them out, and the entry says so.
- `words.csv`: one row for each form of a word. `Printed` has the form as the book gives it, with `{…}` around what it prints in bold. `Cognate_Part` is that part, the one that continues the proto-form in a compound. `Completed` marks 26 second stems that the book shortens (*nìŋ-zak-I, -zaʔ-II*).
- `tones.csv`: the tables of chapter 6. `Number_There` and `Label_There` are what the chapter itself prints. Some of its numbers belong to another set (123 for 125, 416 for 417), and then the label decides.
- `corrections.csv`: 48 places where the punctuation that separates form, meaning and language is broken, and one where the bold print leaves out a letter.
- `edits.csv`: 150 words whose meaning, word class or note is not taken over as printed: misprints (“onself”), word classes in the meaning, and remarks, which are put in other words.
- `other-readings.csv`: 32 sets where § 4.9, chapter 5, chapter 6 or the index has another form than the set itself.
- `sample-review.csv`: the sample that was compared with the book.

## How a set is stored

Set 693 is the entry `pkc-693`; 542.1, 594.1 and 595.1 are `pkc-542a`, `pkc-594a` and `pkc-595a`. The entry has the first form of the heading, and all forms of the heading follow under it in the language of their level. A word has one row under the entry. Its further forms, which are second verb stems and variants, hang on that row and not on the entry. Keys count the words of a set in the order of the book: `vanbik-693:w4:variant:2` is the second form of the fourth word of set 693.

Kuki-Chin verbs have two stems. VanBik marks them I and II, and verbs with one stem INV (pp. 10–14). They are the tags `Kuki-Chin-form-I`, `-form-II`, `-form-III` and `Kuki-Chin-invariant`, each together with `verb`.

## Spelling

The reconstructions keep VanBik's spelling. The book leaves the words in the spelling of each language, which is the column `Original` of Jambu. The form that Jambu shows comes from nine profiles in `conversion/`:

| Profile | Languages | For instance |
|---|---|---|
| `vanbik-lai` | Hakha Lai, Falam Lai, Thado Kuki | doubled vowels are long; ts, tsh → ʦ, ʦʰ; tr, thr → ṭ, ṭʰ; thl → tʰl |
| `vanbik-mizo` | Mizo, Paite | ch, chh → ʦ, ʦʰ; aw → ɔ; ngh → hŋ; final h → ʔ |
| `vanbik-tedim` | Tedim | a: → ā; c → ʦ; ? → ʔ; the tone figures stay |
| `vanbik-mara` | Mara | u [ɯ], ao [u], y [e], aw [ɔ], o [au], after p. 536 |
| `vanbik-khumi` | Khumi | ie [e], ue [ɤ], e [ɛ], oe [ʌ], aw [ɔ], ae [æ], after p. 536 |
| `vanbik-sizang` | Sizang | ht, hk, hp → tʰ, kʰ, pʰ |
| `vanbik-mindat-cho` | Mindat Cho | b, d → ɓ, ɗ; ht → θ; ch → kʰy; gh → x; z → y |
| `vanbik-asho` | Asho | kʻ → kʰ; ʻm → hm; the tone marks after a syllable stay |
| `vanbik-ipa` | Daai, Kaang, Matu, Pangkhua | IPA |

Tones are ´ high, ^ falling, ` low and ˇ rising. Mara has a mid tone too, which the book writes with a macron. Jambu leaves it unmarked, because there the macron marks length. Paite and Mindat Cho have no marks, and Hakha Lai, Sizang, Asho and Khumi only on a part of the words: Hakha Lai leaves out nearly all syllables that end in a stop. In the remarks from chapter 6, H, M, L, F and R are high, mid, low, falling and rising, `s` is a short stopped syllable, Khumi Hc and Lc are high and low in a checked syllable, and the figures of Tedim are 1 rising, 2 low and 3 falling. Chapter 6 reconstructs four tones, *1 to *4.

## Checks

- `read_book.py` accepts only what fits the pattern language, form, meaning, remark. Anything else stops it, so a broken place had to go into `corrections.csv`.
- The headings were compared with § 4.9, chapter 5, chapter 6 and the index, and each difference was looked up on the page. What is left are slips of the book. The STEDT database quotes 1,352 of the 1,358 headings, and 1,342 of them are the same letter by letter; the other ten differ in punctuation or are slips there (*ru(u)y* for *ruuy*, *lian-II* twice).
- The accents of 1,500 words were compared with the tones that chapter 6 gives for them. 1,445 agree. Most of the rest are effects of spelling, and 17 are real differences between the two chapters.
- A random sample of 40 sets with 283 rows (`random.Random("vanbik-2027-01-01")`) was compared with pictures of the pages on 1 January 2027, and with it the tone tables of pp. 472, 488, 499 and 512. No form, meaning, tone or language was wrong.
- The 448 cognate parts were compared with their words. 129 of them begin or end inside a written word, as in Khumi, and one of these was a slip of the book (no. 1112).

Read and checked by Claude Opus 5.6 for Aryaman Arora.
