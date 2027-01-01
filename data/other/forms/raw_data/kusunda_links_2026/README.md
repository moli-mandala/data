# Origins of the Kusunda words

`links.csv` leads the Kusunda words of Watters (2006), Aaley (2021) and Aaley & Bodt (2020) to where they
come from: 304 lines to the reconstructed ground forms of Aaley & Bodt, 59 for the parts of compounds and
phrases, 40 to Nepali and other Indo-Aryan words, and one to another Kusunda word. `build_links.py` writes
them into the etymology files of the three sources (`data/other/forms/etymologies/20260901-…kusunda….csv`)
and stops when a word or an origin no longer has the form that the table gives.

## What was compared

All 877 headwords of Watters and all 161 words of Aaley's *Kusunda Gipan* were compared twice: with the
203 entries of Proto-Kusunda and with the words of Turner's Nepali dictionary, first by a program that
listed the nearest words in form and meaning, then by reading the lists. The lists themselves are not kept.

- **accepted**: form and meaning agree, or differ in ways that the sources show elsewhere (Nepali ā is
  often ə in Kusunda: *ghāu* > *gəi* ‘wound’, *ṭhāũ* > *tʰəwə* ‘place’).
- **uncertain**: the word is probably or perhaps the same, and the note says what does not fit.
- **no line**: no other word of the sources and no Nepali word fits. That is no statement that the word is
  old. Some words were left out because the resemblance is too slight: *dʰundi* ‘fog’ beside Hindi *dhund*,
  *kəpʰera* ‘again’ beside Nepali *pherā* ‘time, turn’, *kapu* ‘Myrica esculenta’ beside Nepali *kāphal*.

The loans that Watters or Aaley & Bodt mark themselves were linked before (review of 2026-09-24) and are not
in the table.

## The entries of Proto-Kusunda

Aaley & Bodt give one ground form for 211 of their 250 meanings, reconstructed from two speakers, and call
them tentative. Until 2026-12-31 they stood among the spoken words of Kusunda in Jambu. Eight of them repeat
another one with a second meaning (*tɐŋ* ‘rain’ and ‘water’) and are one entry with it, so there are 203
entries. The rules for this are in `../aaley_bodt_kusunda_2020/import_kusunda.py`.

A word of the two speakers hangs on the entry of the same meaning unless the source marks it as a loan
from Nepali; those lead to the Nepali word directly.
