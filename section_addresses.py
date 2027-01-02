"""The addresses of the sections of Turner's entries, such as 7705-2, for good.

Many entries have more than one old form, and the build makes an entry of each (``unify_cldf.py``). Other
dictionaries, the site and papers name such a section by its address. So an address must not pass to another form
when a correction puts a form into the entry or takes one out.

``data/cdial/section-addresses.csv`` has every address that was ever given out:

* ``Section`` is what stands there: a suffix (``-kk-``), which Turner names or ``infer_extensions.py`` finds, or a
  form. The star, accents and outer hyphens of a form do not count. ``#2`` marks the second one that is spelled so.
* ``Leads_To`` is empty as long as the build makes the section. Then it names the entry that has its words, and all
  links to the address follow. So do those to a form that was a mere word of its entry (``f_...``) and has a section
  now.

The build keeps the file: it adds new sections, each with the next number of its entry, and leads those that it no
longer makes to the headword. Where the words of one went elsewhere, write that in by hand.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from source_files import legacy_prefix_files

ROOT = Path(__file__).resolve().parent
FILE = Path("data/cdial/section-addresses.csv")  # in the folder of the build, as its other tables
FIELDS = ["Address", "Section", "Leads_To"]
ADDRESS = re.compile(r"(.+)-(\d+)x?")


def spelling(section: str) -> str:
    """What two names of the same section share."""
    if section.startswith("-"):
        return section
    plain = re.sub("(?<![sS])[\u0300\u0301]|[*]", "", unicodedata.normalize("NFD", section))  # the mark of ś is no accent
    return unicodedata.normalize("NFC", plain).strip("- ")


def order(address: str) -> tuple:
    place = ADDRESS.fullmatch(address)
    return (0, int(re.match(r"\d*", place[1])[0] or 0), place[1], int(place[2])) if place else (1, 0, address, 0)


class SectionAddresses:
    def __init__(self, rows=()):
        self.sections = {row["Address"]: row["Section"] for row in rows}
        self.leads_to = {row["Address"]: row["Leads_To"] for row in rows if row["Leads_To"]}
        self.address_of, self.last = {}, {}
        for address in sorted(self.sections, key=self.leads_to.__contains__):  # a section that is made comes first
            self._record(address)
        self.made = set()
        # A word of an old source is called 7-2 until it gets its permanent address, as the second word of file 7.
        self.numbers_of_files = {prefix for prefix in legacy_prefix_files(ROOT) if prefix.isdigit()}

    @classmethod
    def read(cls, path=FILE):
        if not Path(path).exists():
            return cls()
        with Path(path).open(encoding="utf-8", newline="") as handle:
            return cls(list(csv.DictReader(handle)))

    def _record(self, address):
        if not (place := ADDRESS.fullmatch(address)):
            return
        entry, number = place.groups()
        other = self.address_of.setdefault((entry, spelling(self.sections[address])), address)
        if other != address and address not in self.leads_to:
            raise ValueError(f"{FILE}: {other} and {address} are both {self.sections[address]}")
        self.last[entry] = max(self.last.get(entry, 1), int(number))

    def give(self, entry, section, address=""):
        """The address of a section that the build makes: the one it has, else ``address``, else the next number."""
        name, count = section, 1
        while (known := self.address_of.get((entry, spelling(name)))) in self.made:
            count += 1
            name = f"{section} #{count}"
        if not known:
            known = address or f"{entry}-{self.last.get(entry, 1) + 1}" + "x" * (entry in self.numbers_of_files)
            if known in self.sections:
                raise ValueError(f"{known} is {self.sections[known]}, not {name}")
            self.sections[known] = name
            self._record(known)
        elif address and address != known:
            raise ValueError(f"{name} has the address {known}, not {address}")
        self.made.add(known)
        self.leads_to.pop(known, None)
        return known

    def gone(self):
        """Every address without a section, and the entry that has its words."""
        found = {}
        for address in self.sections.keys() - self.made:
            target = address
            while target in self.sections and target not in self.made:
                target = self.leads_to.get(target) or ADDRESS.fullmatch(target)[1]
            found[address] = target
        return found

    def write(self, path=FILE):
        """Write the file anew, and return the sections that came and went."""
        before = SectionAddresses.read(path)
        for address in self.sections.keys() - self.made - self.leads_to.keys():
            self.leads_to[address] = ADDRESS.fullmatch(address)[1]
        with Path(path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(FIELDS)
            for address in sorted(self.sections, key=order):
                writer.writerow([address, self.sections[address], self.leads_to.get(address, "")])
        return self.sections.keys() - before.sections.keys(), self.leads_to.keys() - before.leads_to.keys()


def leads(path=ROOT / FILE) -> dict[str, str]:
    """Every address whose section is gone, and the entry that has its words, as the last build found them."""
    addresses = SectionAddresses.read(path)
    addresses.made = addresses.sections.keys() - addresses.leads_to.keys()
    return addresses.gone()
