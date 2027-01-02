"""The English meanings of the census volumes as their questionnaire has them.

The volumes of the census's Linguistic Survey (Bihar, Jharkhand, Rajasthan, Himachal Pradesh, Sikkim, Tamil Nadu, Uttar
Pradesh, West Bengal, Orissa) asked for the same 536 English words. Their tables have narrow columns, so a word breaks
where the line ends ("mountai n", "darknes s", "maternalu ncle’sdau ghter") or runs into the next one ("to falldown",
"toher,tohim"). One volume types the phonetic letter ɡ in English words, and spreadsheets made TRUE of "true". A word with
such a meaning is not found under its English word, and gets no concept.

``meaning(text)`` gives the prompt as it was meant. Entries are found by their letters alone, whatever the spaces, signs
and capitals; ``READ_AS`` holds misprints and the prompts that an importer has put together with the label of an answer.
"""

from __future__ import annotations

import re
import unicodedata

# Prompts that at least one volume writes with other spaces or signs than here.
PROMPTS = """\
I
after, afterwards
areca nut
arm, hand
beat (a drum)
bedbug
bedstead
bitter gourd
blow (balloon)
break (stick, pot, etc.)
break (stick, pot, rope, etc.)
bridegroom
brother (elder)
brother (younger)
brother-in-law
brother-in-law (elder brother of husband)
brother-in-law (husband's brother)
brother-in-law (wife's brother)
bullock cart
carry (on head, in hand, on shoulder)
catch (chase and catch an animal, something thrown)
cauliflower
coppersmith
courtyard
cry (weep)
cucumber
darkness
dig (dig up)
do (non-specific verb)
drum, trumpet
drumstick
earring
fall down
farmland
fast, quick
fingernail
fly (as a bird)
full moon day
get up
granddaughter
grandmother
groundnut
guard
he, she
his, her
island
it, this
its, of this
jackfruit
jetty, ferry ghat
laugh, smile
lean (against something)
left side
lightning
live (at)
loincloth
maternal uncle
maternal uncle's daughter
matchstick
midwife
moneylender
mother-in-law
mountain
moustache
move (tram)
nurse, midwife
old man
open (a door, eyes, bag)
ploughshare
ridicule, joke
sand
saw
sister (elder)
sister (younger)
sister-in-law
sister-in-law (husband's sister)
sister-in-law (younger brother's wife)
sleep, lie
smallpox
so, thus
sow (seed)
split (wood)
sprinkle
squeeze
squeeze (cloth, lemon)
stand up
stepbrother
stepmother
stepsister
stepson
third
to beat (a drum)
to break (stick, pot, etc.)
to carry (on head, in hand, on shoulder)
to catch (chase and catch an animal, something thrown)
to cry (weep)
to dig (dig up)
to do (non-specific verb)
to fall down
to float
to flow
to fly (as a bird)
to get up
to her, to him
to it, to his
to it, to this
to laugh, smile
to lean (against something)
to me
to move (tram)
to open (a door, eyes, bag)
to ridicule, joke
to sleep, lie
to sow (seed)
to split (wood)
to stand up
to them
to us
to wake up
to wean (a child)
to you
tomato
true
vegetable
wake up
we (exclusive)
we (inclusive)
wean (a child)
wheat (husked)
you (informal)
"""

READ_AS = {
    "ancester": "ancestor", "tommorrow": "tomorrow", "heat (a drum)": "beat (a drum)", "sent": "send", "l": "I",
    "lightening": "lightning", "chilly": "chili", "lean (against smothing)": "lean (against something)", "snail (bi-value)": "snail (bivalve)",
    "barks": "bark (of a tree)", "rice- uncooked(uc.)/cooked(c.)": "rice (uncooked or cooked)",
    # "mskr wet" and "ale wet" both stand for "make wet"
    "wet (mskr wet)": "wet (make wet)", "wet (ale wet)": "wet (make wet)", "to wet(mskrwet)": "to wet (make wet)",
    "brother- Elder , Younger": "brother (elder or younger)", "brother /elder(e.)/younger(y.)": "brother (elder or younger)",
    "brother /elder(e.)/younger(y.) (elder)": "brother (elder)", "brother /elder(e.)/younger(y.) (younger)": "brother (younger)",
    "sister /elder(e.) /younger(y.)": "sister (elder or younger)", "sister /elder(e.) /younger(y.) (elder)": "sister (elder)",
    "sister /elder(e.) /younger(y.) (younger)": "sister (younger)",
    "father’s brother - elder": "father's brother (elder)", "father’s brother- younger": "father's brother (younger)",
    "father’s sister-- elder": "father's sister (elder)", "father’s sister- younger": "father's sister (younger)",
    "animal - tame": "animal (tame)", "animal - wild": "animal (wild)", "paddy-sundried": "paddy (sun-dried)",
    "paddy-parboiled": "paddy (parboiled)", "mustard-ground paste": "mustard (ground paste)",
    "net (for tea) , (for fish)": "net (for tea, for fish)", "right side/hand": "right side (or hand)",
    # the prompt, and behind it the label that the volume gives one of the answers
    "beat (beat a drum)": "beat (a drum)", "burn (self burn)": "burn (self)", "by (by me)": "by (me)", "from (from the)": "from",
    "carry (on head, in hand, on shoulder) (in hand)": "carry (in hand)",
    "carry (on head, in hand, on shoulder) (on head)": "carry (on head)",
    "carry (on head, in hand, on shoulder) (on shoulder)": "carry (on shoulder)",
    "catch (catch) (chase and catch)": "catch (chase and catch)",
    "catch (chase and catch an animal, catch something thrown)": "catch (chase and catch an animal, something thrown)",
    "catch (chase and catch an animal, something thrown) (an animal)": "catch (an animal)",
    "catch (chase and catch an animal, something thrown) (something thrown)": "catch (something thrown)",
    "move (move tram)": "move (tram)", "sow (sow seed)": "sow (seed)", "split (split wood)": "split (wood)",
    "to float (to float)": "to float", "to hit (to hit)": "to hit", "to shoot (to shoot)": "to shoot",
    "to go /go": "to go", "to look/look": "to look", "to run/ run": "to run", "to speak/ speak": "to speak",
}


def _letters(text: str) -> str:
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).lower().replace("ɡ", "g"))


_MEANT = {_letters(prompt): prompt for prompt in PROMPTS.splitlines()}
_MEANT |= {_letters(printed): meant for printed, meant in READ_AS.items()}


def meaning(text: str) -> str:
    """An English meaning of a census volume without the breaks and misprints of its table."""
    if (meant := _MEANT.get(_letters(text))) is not None:
        return meant
    text = " ".join(text.replace("ɡ", "g").replace("’", "'").split())
    text = re.sub(r"\s+([,;:)])", r"\1", re.sub(r"\(\s+", "(", text)).rstrip(" ,:")
    text = re.sub(r"(?<=[^\W\d_])\(", " (", text)
    return re.sub(r"([,;])(?=[^\W\d_])", r"\1 ", text)
