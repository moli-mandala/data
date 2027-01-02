# Tickell 1840, Vocabulary of the Ho language

Lieut. S. R. Tickell, “Vocabulary of the Ho language”, *Journal of the Asiatic Society of Bengal* 9 (1840), no. 107, pp. 1063–1090. The scan is <https://archive.org/details/biostor-293061> (page 1063 is the first page of the PDF). His “Grammatical construction of the Ho language” stands in no. 106 of the same volume, pp. 997–1007 (<https://archive.org/details/biostor-293057>), and explains how he spells. Samuel Richard Tickell died in 1875, so both are in the public domain.

This is the oldest vocabulary of Ho, 75 years older than that of Burrows. Tickell had lived in the Kolhan, the Ho country in Singhbhum, and found nobody who could help him with the grammar. He was an ornithologist too, and the list has some 80 names of birds.

## How it was read

The list goes from English to Ho, under headings such as “Persons” and “Trees”. Claude read the page images and wrote it down entry by entry, compared that with the text layer of the scan, and read every page a second time.

| Table | Lines | What it has |
|---|---:|---|
| `records.csv` | 1,140 | the entries as they are printed. ` / ` separates words, and ` ~ ` spellings of one word. The column Printed has the book's form for the twelve that are misprinted: *tagowtea* for *lagowtea* ‘to be tired’ |
| `readings.csv` | 312 | meanings in today's English (‘pipal tree’ for “peepul”), the word class where no heading gives it, and remarks |
| `repeats.csv` | 82 | words that he gives under several English ones: 72 that are spelt alike, and ten that are not |
| `formed.csv` | 205 | compounds and derived words, with the words they are made of |

## What is installed

1,119 rows.

- **Repeated words** are one row with all its meanings and pages: *essoo* ‘many; very many; very’.
- **Verbs** stand without the *-teá* of the infinitive, which Tickell prints with every one of them: *jōme* ‘to eat’ for *jōmeteá*.
- **Other spellings.** 30 rows are further spellings of another row.
- **Compounds.** 205 rows name the words that they are made of: *beer seem* ‘jungle cock’ has *beer* ‘forest’ and *seem* ‘cock’. They have no etymon of their own. Where the book lacks one of the two words, only the other one is named.
- **Word classes** follow from the headings. Most names of animals and plants that are out of use, such as “gower” for the gaur, have their present name in the column Gloss. `records.csv` keeps the old one.
- From the grammar come the pronouns (pp. 999–1001) and two nouns (p. 998).

Left out are 33 names of places, rivers and persons (pp. 1079–1080), five entries that only name another one, and the dialogues (pp. 1080–1090).

## Spelling

Tickell wrote what he heard in the English way. `conversion/tickell-ho.txt` turns his letters into Jambu's: *booroo* ‘mountain’ is `būrū`, *sukám* ‘leaf’ `sakām`, *mȳoom* ‘blood’ `maiūm`.

- He explains the vowels on p. 997: *á* as in “father”, *é* as in “prey”, *ee* as in “sheep”, *ȳ* as in “fly”, *ō* as in “bone”, *oo* as in “fool”. His *ï* is the short vowel of “skip”. *u* is that of “sun”, as in the English spelling of Indian names.
- A consonant written twice shows that the vowel before it is short, so it is single in Jambu's form: *hattoo* ‘village’ is `hatū`.
- He does not mark the dotted consonants (*ḍ*, *ṭ*, *ṇ*) or the checked vowels. *dah* ‘water’ has its check in the *h*.
- *ṛ* is lost, as in all later books of Ho: *koolá* ‘tiger’, *oá* ‘house’. Where Burrows has *hoio* ‘wind’, Tickell has the same.
- He has *danta* for ‘teeth’, where the later books of Ho have `ḍaṭa`.

## Munda etyma

373 words stand under a Munda etymon, eleven of them as uncertain. The words were compared with all Munda words that Jambu has, by sound and meaning, and Claude read every proposal. The note of each link names a word that the cognate set cites.

## Loans

117 words are linked as borrowed, ten of them as uncertain. Tickell marks eleven words as Oriya (“Ooria”), and all of these have a source word, though not always an Oriya one: for *soka* ‘diviner’ it is Bihari *sokʰā* ‘wizard’. The other links are Jambu's own.

| Words | The link leads to |
|---:|---|
| 107 | 100 entries of Turner's *Comparative Dictionary of the Indo-Aryan Languages* |
| 3 | 3 words of Praharaj's Odia dictionary that Turner does not have, such as *toṭā* ‘grove’ |
| 2 | 2 source words that Jambu did not have, in `../../../params/20270101-tickell-loan-donors.csv`, with the page in Platts's Urdu dictionary |
| 5 | other words that Jambu had already without an entry in Turner, such as Oriya *gauḍa* ‘cowherd’ for *gow* |

- A link names the entry from which the word comes in the end, and not the language that gave it to Ho.
- Without a link are words that may as well be native, and some that look borrowed but whose source was not found.

All links are in `../../etymologies/20270101-tickell-ho.csv`. The source of each ends with `claude-opus-5-6`, because Claude Opus 5.6 worked it out.

## Rebuild

```sh
make ingest SOURCE=20270101-tickell-ho
```

The importer reads only the four tables beside it. `tickell-audit.jsonl` says for every entry what became of it, and `tickell-sample.json` has 20 rows that were compared with the pages (`tickell-sample-review.csv`).
