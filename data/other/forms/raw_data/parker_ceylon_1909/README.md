# Parker's words of the Vedda and of the hunters (1909)

Henry Parker, *Ancient Ceylon: an Account of the Aborigines and of Part of the Early Civilisation* (London: Luzac,
1909), “The Vaedi and Kaele-basa Vocabularies”, pp. 123–132. [Scan](https://archive.org/details/ancientceylonacc00park);
in the public domain. The table on pp. 125–132 has four columns, English, Sinhalese, “Kaele-basa” and “Vaedi”.
The last two are in Jambu:

- **Vedda** (236 words). Parker calls the speech “to a great extent the colloquial Sinhalese tongue”, with terms of its
  own for wild animals and a few other things, and his list “extremely deficient”. *N* marks words taken from the
  writings of Hugh Nevill (1886).
- **Kǣlē-bāsa**, ‘jungle language’ (159 words). Sinhalese of the Kandyan country and the Vanni use it in the forest while
  they look for honey or hunt, because the usual names of the animals would bring bad luck. Words that deny
  something are avoided too, so that *bōyi* ‘much’ stands for ‘not enough’. The list is “nearly complete”; not every word
  is used in every district. It is Sinhalese, and in Jambu a dialect of Sinhala.

`words.tsv` has a line for each word, `left_out.tsv` the one entry without a word. Correct a reading there and run

    python3 data/other/forms/raw_data/parker_ceylon_1909/import_source.py --install

The script writes the CSV, `parker-ceylon-audit.jsonl`, `parker-ceylon-manifest.json` with the checksums and
`parker-ceylon-sample.json` with 20 rows drawn at random. It needs neither the network nor the scan.

## Rows

Where the table gives several words in one cell, each is a row; 25 that differ only in spelling or sound from
another word of the list are its variants. Feminines and plurals are in the note of their word. A word that
stands under several English headwords is one row, and its `Printed` column names them all. Where a cell is empty,
Veddas or hunters say the ordinary Sinhalese word, and there is no row.

## Reading and spelling

The table was typed from the page images and read against them a second time. `conversion/parker-ceylon.txt` turns the
spelling into Jambu's: *w* is *v*, *ă* is *a*, and *n* with a ring below is *ŋ*. *c* is “pronounced like the English ch in
church”. *Wida-bacca* ‘to shoot’ (p. 131) has a mark below the first *a* of its second part that the book does not explain.

## Origins

| | Vedda | Kǣlē-bāsa |
|---|---:|---:|
| words | 236 | 159 |
| led to another word | 200 | 128 |
| of these uncertain | 39 | 20 |

The links are in `data/other/forms/etymologies/20270101-parker-ceylon.csv`, and those between two words of one column
under `Kind` and `Of` in `words.tsv`. Parker prints no origins. Every word was looked up in Carter's and Turner's
Sinhala and in the two Vedda lists of the Seligmanns and of de Silva.

- A Vedda word that is a Sinhala word is a loan from it (*hocca* ‘wild pig’ from *hossa* ‘snout’). A Vedda word without such
  an origin leads to the same word in the other two lists.
- A hunters' word is as a rule an ordinary Sinhala word in a hidden sense and is linked as a variant of it (the bear
  is *uyangowwā* ‘gardener’), or it is formed from one (the elephant *usallā* from *usa* ‘height’). Compounds lead to
  their parts.

The two older Vedda lists were gone through again on this occasion, beside the etymological commentary in the
Seligmanns' book. 240 more of their 1,016 words now lead to a Sinhala word or to the same Vedda word in another list.
