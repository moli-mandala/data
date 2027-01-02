"""Two answers in one cell of a word list: one word in two spellings, or two words (alternates.py)."""

import pytest

from alternates import look_alike

ONE_WORD = """
hɑftʌ ɑwtʌ week | spoʒmʌi spogmʌi moon | tsʌʈʌk tsʌʈʌke hammer | our wor fire | dud duth smoke | sɪn sind river
tʌbʌr tʌbʌrgʌi axe | moʈpʌli pʌli groundnut | xɑwʌn xɑwʌnd husband | lʌŋgrʌi nʌŋgrɑi mortar | tsʌ cʌ what
bujʌ bujnʌ monkey | cɑːɽu jɑɽu broom | mʌj mʌc buffalo | bi vi twenty | nʌziq nʌzdik near | kéɫo kéɽo knife
kɪdʌr kʊdʌr where | pɑnj pɑnc five | nɛɽe nɪɖe near | wriʒe wrije rice | jɑru jɑrugʌi broom | siŋ sɪŋgh horns
ɡiʃima sɨmma black | boka ɡip̚pok̚ white | khol kholgrik twenty | ʃi ʃija die | tʃhiʔa tʃhiʔja sweet
ɛtkʰɛ ɛtxɛ leaf | nõ nʌ̃wĩ new | cẽ ce six
"""
TWO_WORDS = """
sin dɑryɑb river | wʌr dʌrwɑzʌ door | rʌse pʌɽʌi rope | sonɑ srʌ_zʌr gold | xʌʈʌ cʌkʌɽ mud | stʌr ɣʌʈ big
deh grɑm village | cɑku kutɛr knife | kʌpɑl sor head | dʌriɑ nʌdi river | hʌwʌ cʌqʌɽ wind | phʌl frut fruit
ʈʌŋg jʌŋg leg | mʌndɑ gʌndɑ bad | bhɑɫɳɑ sɑɫnɑ burn | cɑku cori knife | lo bɑro millet | wʌnʌ buʈe tree
lɔbon nun salt | ʃagoɾ ʃɔmudɾo sea | baɽi ghɔr house | ʈʃhad ʈʃal roof | hur dahar road | hɨndi pɨurɨ liquor
kãth bhit wall | maɾup itao friend | ɡɔtokal kalke yesterday | em nam we | pɽʌk brexnɑ lightning
"""


def cases(text):
    return [tuple(line.split()) for line in text.replace("\n", "|").split("|") if line.strip()]


@pytest.mark.parametrize("form, other, meaning", cases(ONE_WORD))
def test_spellings_of_one_word(form, other, meaning):
    assert look_alike(form, other) and look_alike(other, form), meaning


@pytest.mark.parametrize("form, other, meaning", cases(TWO_WORDS))
def test_two_words(form, other, meaning):
    assert not look_alike(form, other) and not look_alike(other, form), meaning


def test_words_without_consonants():
    assert look_alike("ɑ", "o") and not look_alike("ɑ", "tɑ")
