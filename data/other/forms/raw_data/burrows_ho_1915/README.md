# Burrows 1915, Ho Grammar (with Vocabulary)

Lionel Burrows, *Ho Grammar (with Vocabulary)*, printed at the Catholic Orphan Press, Calcutta, 1915. The Ho-English vocabulary stands on pp. 149–183. The scan is <https://archive.org/details/hogrammarwithvoc00burruoft> (page *p* of the book is page *p* + 14 of the PDF). A book of 1915 is in the public domain in the United States. Elsewhere it depends on the year of the author's death, which is not known here.

Burrows belonged to the Bengal Provincial Civil Service and had been in charge of the Kolhan, the Ho country in Singhbhum, for three years. He wrote down the speech that he had learnt there, because the only textbooks were for Mundari. Only the vocabulary is installed. The grammar (pp. 1–148) is not.

## How it was read

The text layer of the scan loses the long marks and the dots, so Claude read the page images and wrote the vocabulary down entry by entry. After that every page was compared with the text layer, and headwords with a dot, or with a *d* or *t* that could have one, were looked up on enlarged images. Seven headwords had been misread.

`records.csv` is the result, with one line for each printed entry. ` | ` separates headwords that a brace joins. Three small tables hold what was decided by hand:

| Table | Lines | What it has |
|---|---:|---|
| `corrections.csv` | 11 | misprints, such as *ismpárá* for *simpárá* |
| `readings.csv` | 92 | entries with a remark beside the meaning, and 14 that give two meanings, or two words, in one entry |
| `formed.csv` | 315 | headwords that are formed from other headwords, with these |

## What is installed

1,904 rows from 1,860 entries. 48 rows are further spellings of a headword. One entry stands twice in the book and gives one row.

- **Formed words.** 315 rows name the headwords from which they are formed: *ir-sengel* ‘matches’ has *ir* ‘to rub’ and *sengel* ‘fire’. They have no etymon of their own.
- **Remarks and examples** are notes (“Sometimes used also for the whole body.”).
- **Word classes** are tags. Burrows says of every noun whether it is animate or inanimate, and of a verb whether it is transitive, intransitive, passive, reflexive, reciprocal or impersonal.

## Spelling

Burrows explains his letters on pp. 6–10, and `conversion/burrows-ho.txt` turns them into Jambu's.

- *á* is the vowel of “father” and *a* that of “rural”. He marks no other vowel.
- *ṇ* only says that the vowel before it is nasal, like the Bengali candrabindu. It is a tilde in Jambu's forms.
- He never writes *y*: *aiub* ‘evening’, *hoio* ‘wind’ and *doeá* ‘back’ have it in other books.
- Mundari *ṛ* is lost in Ho, so two vowels often stand where Mundari has one on each side of it.
- He hears the checked vowels and leaves them unmarked. Only where two words would look the same does he write the vowel twice: *uru* ‘beetle’, *uruu* ‘to remember’.
- Loans lose the breath of their stops and an *h* inside the word: *ṭik* ‘right’ from *ṭhīk*, *káni* ‘a tale’ from *kahānī*.

## Munda etyma

544 words stand under a Munda etymon, nine of them marked as uncertain. `../munda_etyma_1985/link.py` links 370, because a cognate set of Stampe's or Pinnow's cites the same word of Ho or of a sister language. 174 words that it passes over were linked by hand to the same etyma; the note of each names the word of the set.

## Loans

324 words are linked as borrowed, eight of them as uncertain, in `../../etymologies/20261231-burrows-ho.csv`. Burrows marks no loans, so the links are Jambu's own. The source of each link that Claude made by reading ends with `claude-opus-5-6`, the key of Claude Opus 5.6, after the work that it rests on.

| Words | The link leads to |
|---:|---|
| 255 | 239 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages* |
| 6 | 6 words of Praharaj's Odia dictionary that Turner does not have |
| 3 | 3 source words that Jambu did not have, in `../../../params/20261231-burrows-loan-donors.csv`, with the page in Platts's Urdu dictionary |
| 60 | source words that other lists had brought in already, most of them Persian, Arabic or English |

- A link names the entry from which the word comes in the end, and not the language that gave it to Ho. Some are Odia, which is spoken south of the Kolhan: *saitibá* ‘to keep’ still has the ending of the Odia infinitive *sāitibā*.
- In names of trees and animals with a general word, such as *dáru* ‘tree’ or *merom* ‘goat’, the origin is that of the other part, and the note says so. Other compounds have no link.
- Without a link are words that may as well be native, sound imitations, and a few that look borrowed but whose source was not found: *ciḍā* ‘rag’, *polā* ‘ring’, *bamal* ‘lost’.

## Rebuild

```sh
make ingest SOURCE=20261231-burrows-ho
```

The importer reads only the four tables beside it. `burrows-audit.jsonl` says for every entry what became of it, and `burrows-sample.json` has 20 rows that were compared with the pages (`burrows-sample-review.csv`).
