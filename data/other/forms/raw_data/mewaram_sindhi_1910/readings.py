"""How each form is read: from the vowel signs that the book prints, and where it leaves some out, from vowels.csv.

`evidence` in vowels.csv says where the missing vowels come from:
    read                     read by hand
    article                  the same letters are pointed in another word of the article (its headword, mostly)
    elsewhere, same meaning  the same word is pointed in another article
    elsewhere                the same letters are pointed elsewhere, with another meaning
    Turner                   CDIAL prints the word
    function word            a common particle or verb
    model                    a small letter model, trained on the pointed words of the book; `confidence` is its own estimate
    printed                  nothing is missing; the spelling needed a decision
    open                     a phrase with a vowel that nothing settles: no transliteration is given
"""
import csv
import re

from sindhi import clean, roman

SURE = .8                                                # of the readings above this, about nine in ten are right
GUESSES = ('model', 'elsewhere', 'elsewhere, same meaning')  # the evidence that has a measured confidence worth weighing


def place(page, entry):
    number, part = re.fullmatch(r'(\d+)([a-z]?)', entry).groups()
    return int(page), int(number), part


class Readings:
    def __init__(self, path):
        with open(path, encoding='utf-8', newline='') as handle:
            self.table = {(place(row['page'], row['entry']), clean(row['word'])): row for row in csv.DictReader(handle)}
        self.used = set()

    def row(self, form, at):
        key = tuple(at), clean(form)
        if key in self.table:
            self.used.add(key)
        return self.table.get(key)

    def __call__(self, form, at):
        """the transliteration; '?' stands for a vowel that nothing settles"""
        row = self.row(form, at)
        return row['roman'] if row and row['roman'] else roman(clean(form))

    def doubtful(self, form, at):
        """the vowels were supplied by the model or from a look-alike, and the evidence is weak"""
        row = self.row(form, at)
        return bool(row) and (row['evidence'] == 'open' or row['evidence'] in GUESSES and float(row['confidence']) < SURE)

    def quoted(self, form, at):
        """the transliteration for a running text, or '' where it would be a guess"""
        text = self(form, at)
        return '' if '?' in text or self.doubtful(form, at) else text

    def supplied(self, form, at):
        """(evidence, confidence) of the vowels that the print leaves out, or None"""
        row = self.row(form, at)
        return (row['evidence'], row['confidence']) if row else None
