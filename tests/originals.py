"""Scanned books and other originals that the repository does not hold.

The repository is public, so the PDFs that were transcribed stay on the computers of the people
who transcribed them (in ``../tmp/pdfs``). A test that needs one checks it wherever it is present.
Elsewhere the test still runs everything that does not need the book, and says in pytest's warnings
summary which check was left out. Files that the repository does hold are never excused.
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

DATA = Path(__file__).resolve().parents[1]


class NotCheckedHere(UserWarning):
    """A comparison with an original was left out because the original is not on this computer."""


class _Absent(type(Path())):
    """The path of an absent original that reports the size recorded for it."""

    recorded_size = None

    def stat(self, **kwargs):
        return SimpleNamespace(st_size=self.recorded_size)


def present(path, check="its checksum"):
    """Whether an original is here; if it is not, report the ``check`` that is left out."""
    path = Path(path)
    if path.exists():
        return True
    warnings.warn(f"{path.name} is not on this computer: {check} was not checked", NotCheckedHere, stacklevel=3)
    return False


def accept_recorded(monkeypatch, module, hasher, checksums):
    """Let ``module`` take the recorded checksum of each original that is absent.

    ``hasher`` is the name of the module's checksum function. All other files, and every original
    that is present, are still read and compared.
    """
    absent = {Path(path): checksum for path, checksum in checksums.items() if not present(path)}
    if absent:
        real = getattr(module, hasher)
        monkeypatch.setattr(module, hasher, lambda path: absent[path] if path in absent else real(path))
    return absent


NAIR_2013 = DATA.parent / "tmp/pdfs/tribal-languages-kerala-nair2013.pdf"


def accept_nair_2013(monkeypatch, installer, approval, logs=()):
    """The installers of the Kerala lists pin Ravi Sankar S. Nair's book, and some a test log.

    The book is on languageinindia.com (July 2013). The logs were never put into the repository.
    ``approval`` is the file that records their checksums.
    """
    approval = Path(approval)
    recorded = json.loads(approval.read_text(encoding="utf-8"))
    package = approval.parents[1] if approval.parent.name == "installation" else approval.parent
    checksums = {NAIR_2013: recorded["source_pdf_sha256"]}
    checksums.update({package / name: recorded["files"][name] for name in logs})
    return accept_recorded(monkeypatch, installer, "file_hash", checksums)


def with_recorded_size(monkeypatch, module, name, size):
    """Give the absent original in the module's constant ``name`` the size recorded for it."""
    path = getattr(module, name)
    if not path.exists():
        stand_in = _Absent(path)
        stand_in.recorded_size = size
        monkeypatch.setattr(module, name, stand_in)


def load(path, name=None):
    """Import a script of a source package under its own name."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name or f"{path.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_main(monkeypatch, capsys, module, *arguments):
    """Run a script's ``main`` as the command line would, and return what it printed."""
    monkeypatch.setattr(sys, "argv", [module.__file__, *arguments])
    capsys.readouterr()
    assert not module.main()
    return capsys.readouterr().out
