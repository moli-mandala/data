# Origins shared between the Munda dictionaries (2027-01-01)

This is the review of links that were added to words already in Jambu. No source and no form is new.

| | |
|---|---|
| List | 2,123 Munda words without an origin although another dictionary of the same language has the same word under one |
| Written | 1,637 links in the etymology sidecars of 52 sources, 12 second possibilities, and the new `data/munda/etymologies.csv` with 42 links |
| Corrected | 11 older links, and two words that Peterson's importer derives from the entry that they are printed under |
| Table of decisions | `data/other/forms/raw_data/shared_origins_2027/words.csv` |
| Tests | `tests/test_shared_origins.py` |

## The list

A program had compared the words of each language by spelling and meaning. Claude read all 2,123 pairs.

| decision | words |
|---|---:|
| the origin is taken over | 1,588 |
| linked by hand: the pair shows the origin, but the other word's own link is wrong, missing or leads to a formed word | 18 |
| left out: the other word is only a spelling of, or formed from, a word that has no origin itself | 489 |
| left out: Rau puts the other word in parentheses | 11 |
| left out: the other word leads to a compound or a formed word | 6 |
| left out: another word, a compound, an imitated sound, or the other link no longer stands | 11 |

Of the 1,637 links, 31 of them for words outside the list, 1,206 lead to an entry of CDIAL, 220 to another source
word, 198 to a Munda etymon, and 13 to the word from which the word is formed. The largest share belongs to Donegan
and Stampe's Kharia dictionary (633), because Peterson's has the same words with their origins.

**What a link says.** It names the etymon and the etymology's source just as the other dictionary's link does, and after
them `claude-opus-5-6`, because Claude Opus 5.6 judged that the two words are the same. The note names the other
dictionary, so that a reader sees whose etymology the link repeats.

## Corrected links

- Ho `bakai` and `bakkai` 'garden' come from CDIAL 11595 *\*vāsakula* and not from Persian.
- Gutob `urei` 'fly' is the insect and belongs to the Munda word for it, not to CDIAL 1697 *uḍḍīyatē* 'flies up'.
- Kharia `jama` 'collect' is Arabic *jamaʿ* through Hindi and not CDIAL 10428.
- Kharia `baharte` 'outside' (Peterson) comes from CDIAL 9226 *\*bāhira*, and `adharait` 'midnight' from 671
  *ardʰarātra*. Peterson's importer derives the first from `bahana` 'pretext', the entry above it, and the second from
  `haʔɖo`, the entry under which it is printed.
- **`par`, `parom` and `paro` 'across, to cross'**, twelve words in nine dictionaries, are now uncertain loans of CDIAL
  8100 *pārá*. Rau's etymon *\*pəˀt* stays as the second possibility. Seven of the twelve had it as their only origin,
  and five had none. Bhaduri's Mundari `pārom` has the same two links.

## Rau's parentheses

Rau's table of Munda cognates (2019) puts 42 words wholly in parentheses, such as Korku `naŋga` 'foot' and Gutob
`moɖo` 'big'. Neither the table's description nor its readme says why. Most of them do not fit the sounds of their set.
39 of the links stay, but are uncertain now, and the note says that the parentheses are his. The other three are words
for 'new' (Santali `nãwã`, Mundari `nawã`, Ho `nama`) and loans of CDIAL 6983 *náva*.

## Found beside the list

16 words that earlier reviews had left open have a link now: Sora, Juray and Remo words for 'unripe mango', four forms
of `isin` 'to cook' in Asuri, Birhor and Kera Mundari, Ho `diuri` 'priest', Juang `sabɔḷɔ` 'crowbar', Ho `cabi` 'key'
(two entries), words for 'lotus, lily' in Ho, Kharia and Juang, and Birhor `ṭaṛ` 'armlet' (two entries).

## Still wrong

Peterson's `baher barwi` 'Outer Barwe' still has `bahana` 'pretext' as its first part instead of `baher` 'outside'. The
link comes from his importer, whose input has to be made from the PDF of his dictionary, and the site that has the PDF
does not allow automatic downloads. A sidecar row cannot mend it, because Barwe has no origin.

## Quality

- The origin of each word equals that of the same word in the other dictionary. A test compares them.
- The note of each link names the word as its own source spells it, and the dictionary that it names has the origin.
- No word has two origins of the first rank.

## Tests until the next rebuild

The links lead to words that are in the compiled tables already. Tests that compare links and tables would
report them as lost. `tests/compiled.py` therefore treats the words of this list as one batch that waits for the
rebuild, as long as none of its links is in the tables. Once one is there, all have to be.

## Not done here

- The compiled tables, `data/form-identities.csv` and the browser database are not part of this change.
- The 517 words of the list that stay open.
