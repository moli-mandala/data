# Learned Sanskrit words of eight dictionaries (2 January 2027)

Turner's *Comparative Dictionary* (CDIAL) leaves out most of the Sanskrit words that the modern languages took from books. Words such as
Urdu *sĩhāsan* 'throne' and Marathi *mr̥gamad* 'musk' therefore had no origin in Jambu. Since Macdonell's *Practical Sanskrit
Dictionary* (1893, [60,824 rows](20270102-macdonell-sanskrit-review.md)) is in the repository, they can lead to it. This pass by Claude
Opus 5.6 gave 72,624 words an origin that neither their own dictionary's importer nor the
[earlier pass](20261231-origins-review.md) had linked. The rows are in `data/other/forms/etymologies/<source>.csv`.

| source | words | borrowed | derived | compounds |
|---|---:|---:|---:|---:|
| `20261231-praharaj-odia` | 34,227 | 13,951 | 7,541 | 12,735 |
| `20261231-molesworth-marathi` | 12,818 | 6,094 | 1,141 | 5,581 |
| `20261231-biswas-bengali` | 6,721 | 4,392 | 1,161 | 1,168 |
| `20261231-candrakanta-assamese` | 6,306 | 4,199 | 620 | 1,487 |
| `20261231-mcgregor-hindi` | 6,013 | 4,225 | 1,689 | 99 |
| `20261231-platts-urdu` | 3,407 | 2,481 | 831 | 95 |
| `20261231-callewaert-bhakti` | 2,107 | 1,627 | 221 | 259 |
| `20261231-turner-nepali` | 1,025 | 777 | 102 | 146 |
| together | 72,624 | 37,746 | 13,306 | 21,570 |

Two Marathi words, *pūr* 'flood' and *pār* 'across', are inherited and stand in no column.

## What a link says

- **`borrowed`**: the word itself is the headword. Urdu *aparāhna* 'afternoon' is *aparāhṇa*, and Assamese *prazatna* is *prayatna*.
- **`derived`**: it is formed from the headword, and Macdonell does not have it as a whole. Bengali *anujjval* 'dim' comes from *ujjvala* 'bright'.
- **`component`**: it is made of two or more headwords, one line for each: Odia *keḷikīrṇṇa* 'camel' of *keli* 'sport' and *kīrṇa* 'covered'.
- **Where it leads.** To Turner's entry where his headword is this very word (4,047 entries), and otherwise to Macdonell's own row
  (18,074 rows), which itself says from what it is formed and under which entry of Turner's it belongs.
- **`Source`** cites the book that the link rests on, followed by `claude-opus-5-6`: Praharaj's own article where he names the Sanskrit
  parts (13,127 words), Monier-Williams's dictionary where only he shows how a word is made (5,758),
  and otherwise Macdonell's page or Turner's number.

## How the words were found

1. **Spelling.** The Indic spelling of every open word was compared with Macdonell's headwords. Allowance was made for what the modern
   languages change: the lost final *a*, the nominatives in *-ā*, *-ān*, *-āḥ* and *-ī*, *b* for *v*, *j* or *z* for *y*, double letters after *r*.
2. **Meaning.** A program that was trained on words with a known origin judged whether the two are one word. Equal spelling alone proves
   little in words of one syllable and nearly everything in long ones.
3. **Parts.** Words that are no headword were divided into headwords, first as Praharaj or Monier-Williams divides them and then by program.
4. **Reading.** Some 6,900 words of the less certain classes were read one by one. About 1,600 were corrected or left out.

## How they were checked

- **A second opinion on Platts.** The thread that works on Platts's dictionary compared all 3,417 links of its words with its own reading of his
  etymologies. 45 of them, 1.3%, needed another headword. They are corrected.
- **The same slips elsewhere.** In most of the 45 the word had been derived from a part although Macdonell has it as a whole. All 3,442
  words of the eight dictionaries where that could be so were read, and 918 of them lead to the word itself now.
- **Random sample.** Of 120 links drawn after that, all 40 loans, all 40 compounds and 36 of 40 derived words are right. Three of the other four
  are mended: *nārika* 'aquatic' comes from *nāra* 'water' and not from *nara* 'man'. In the fourth, *santoḷana* 'frying' from *saṃtul* 'to weigh
  together', the base is the one that Praharaj names.
- **Addresses.** In a trial build of all tables the rows of Macdonell's dictionary got exactly the addresses that the links name.
  `tests/test_learned_words_2027.py` compares each address with the headword in the note, because these addresses change if a row is
  put in above others before the next rebuild.
- No link leads in a circle, and no word has a second origin in its dictionary's own file.

## What stays open

Some 5,000 words have a headword that looks like theirs, but not surely enough. Words that only Monier-Williams has (*yaśada* 'zinc') wait
until his dictionary is in Jambu. Going by the samples, about one link in thirty is still wrong, mostly among the derived words.
