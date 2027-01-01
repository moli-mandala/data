"""Read the Sanskrit equivalent in the bracket of a headword, without asserting historical ancestry.

Sheth's title calls these words Sanskrit equivalents; दे in the bracket means देश्य-शब्द (frontmatter
PDF p. 2).  ``sheth_rows.py`` gives a row of its own to a bracket with one clear equivalent; roots with
their prefixes, alternatives and uncertain readings stay in its audit.
"""
from __future__ import annotations

import importlib.util
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COLUMNS = ['ID', 'Entry_ID', 'Compared_Entry_ID', 'Relation', 'Direction', 'Confidence', 'Source', 'Evidence']
spec = importlib.util.spec_from_file_location('sheth_devanagari', ROOT / 'data/other/params/raw_data/wiktionary_piir.py')
transcription = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcription)
WORD = re.compile(r'[अ-औक-हळािीुूृॄॢॣेैोौंँः्ॠॡऽ]+\Z')


def extract(text):
    text = unicodedata.normalize('NFC', text.strip())
    if not text:
        return {'status': 'absent'}
    desya = re.match(r'^दे(?=$|[.\s])\.?\s*', text)
    if desya:
        text = text[desya.end():].strip()
        if not text:
            return {'status': 'desya-label'}
    if '+' in text:
        return {'status': 'compound-analysis', 'components_raw': text.split('+')}
    if not WORD.fullmatch(text):
        return {'status': 'unresolved-expression', 'expression': text}
    roman = transcription.devanagari_to_iast(text)
    if not roman or not re.fullmatch(r"[a-zāīūṛṝḷḹṅñṇṭḍśṣḥṃ\u0310']+", roman):
        return {'status': 'unresolved-transcription', 'expression': text}
    # Same explicit long-e/o display convention as the Sheth headword profile.
    roman = roman.replace('e', 'ē').replace('o', 'ō')
    return {'status': 'sanskrit-equivalent', 'native': text, 'form': roman,
            'desya': bool(desya), 'relation': 'related', 'direction': 'undetermined'}
