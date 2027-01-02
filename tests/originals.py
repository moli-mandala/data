"""Scanned books and other originals that the repository does not hold.

The repository is public, so the PDFs that were transcribed stay on the computers of the people
who transcribed them (in ``../tmp/pdfs``). A test that needs one checks it wherever it is present.
Elsewhere the test still runs everything that does not need the book, and says in pytest's warnings
summary which check was left out. Files that the repository does hold are never excused.
"""

import functools
import importlib.util
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import yaml

import form_corrections
import source_meta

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


def records_apart(tree):
    """Settings as they were approved, when a list kept each of its records as a word.

    Since then a word that one village gives several times with one meaning is one entry in most word lists
    (``identity: dedupe_by_meaning: village``).
    """
    for block in (tree.get("defaults", {}), *tree.get("sources", {}).values()):
        identity = block.get("identity", {})
        if identity.get("dedupe_by_meaning") == "village":
            del identity["dedupe_by_meaning"]
            identity["dedupe_by_entry_key"] = True
    return tree


def without_letter_table(settings, *others):
    """The approved settings of a source but for the part that says how its words are converted.

    ``others`` are more (section, name) pairs of settings that came after the approval.
    """
    tree = records_apart(yaml.safe_load(Path(settings).read_text(encoding="utf-8")))
    for block in (tree.get("defaults", {}), *tree.get("sources", {}).values()):
        block.pop("transcription", None)
        for section, name in others:
            if name in block.get(section, {}):
                del block[section][name]
                if not block[section]:
                    del block[section]
    return tree


def as_reviewed(monkeypatch, stem, reviewed, *hashers):
    """Read a source as it was approved: by the settings in its package, without the corrections made since.

    Some lists were approved with their words as printed. Their letter table came later, and so did
    ``data/other/form-corrections.csv``; the package stays as it is. ``hashers`` are (module, name) pairs
    of checksum functions: for the installed settings they return the checksum of the approved ones.
    The two may only differ in the letter table.
    """
    installed, reviewed = DATA / f"data/other/forms/{stem}.yaml", Path(reviewed)
    assert without_letter_table(installed) == without_letter_table(reviewed)

    def instead(function):
        return lambda path: function(reviewed if Path(path) == installed else path)

    monkeypatch.setattr(source_meta, "_load_yaml", instead(source_meta._load_yaml))
    monkeypatch.setattr(source_meta, "load", functools.lru_cache(maxsize=1)(source_meta.SourceMeta))
    monkeypatch.setattr(form_corrections, "load", lambda *args: {})
    for module, name in hashers:
        monkeypatch.setattr(module, name, instead(getattr(module, name)))


def with_records_apart(monkeypatch):
    """Read every source with the identity that it had at its approval (see ``records_apart``)."""
    load_yaml = source_meta._load_yaml
    monkeypatch.setattr(source_meta, "_load_yaml", lambda path: records_apart(load_yaml(path)))
    monkeypatch.setattr(source_meta, "load", functools.lru_cache(maxsize=1)(source_meta.SourceMeta))


# The settings that were approved for each of Nair's lists of the tribal languages of Kerala.
NAIR_REVIEWED = {
    "adiya": "source-stage/20260927-nair-adiya.yaml",
    "aranadan": "root-review/proposed-settings.yaml",
    "betta-kurumba": "metadata-amendment/20260927-nair-betta-kurumba.yaml",
    "cholanaickan": "20260927-nair-cholanaickan.yaml",
    "irula": "installation/20260927-nair-irula.yaml",
    "kakkala": "source-stage/20260927-nair-kakkala.yaml",
    "kani": "20260927-nair-kani.yaml",
    "kurichiya": "20260927-nair-kurichiya.yaml",
    "malamuthan": "20260927-nair-malamuthan.yaml",
    "malaveda": "installation/20260927-nair-malaveda.yaml",
    "mannan": "installation/20260927-nair-mannan.yaml",
    "muduga": "source-stage/20260927-nair-muduga.yaml",
    "mullu-kurumba": "installation/20260927-nair-mullu-kurumba.yaml",
}


def nair_reviewed_settings(name):
    return DATA / "data/other/forms/raw_data" / f"nair_{name.replace('-', '_')}_2013" / NAIR_REVIEWED[name]


def nair_as_reviewed(monkeypatch, name, *hashers):
    """One of Nair's lists as approved, with its words as the book prints them (see ``as_reviewed``).

    tests/test_nair_letters.py checks the letters that they have now.
    """
    as_reviewed(monkeypatch, f"20260927-nair-{name}", nair_reviewed_settings(name), *hashers)


NAIR_2013 = DATA.parent / "tmp/pdfs/tribal-languages-kerala-nair2013.pdf"


def accept_nair_2013(monkeypatch, installer, approval, logs=()):
    """The installers of the Kerala lists pin Ravi Sankar S. Nair's book, the settings and some a test log.

    The book is on languageinindia.com (July 2013). The logs were never put into the repository.
    ``approval`` is the file that records their checksums. The installed settings count as the approved
    ones where only the letter table is new (``nair_as_reviewed``).
    """
    approval = Path(approval)
    recorded = json.loads(approval.read_text(encoding="utf-8"))
    package = approval.parents[1] if approval.parent.name == "installation" else approval.parent
    name = package.name.removeprefix("nair_").removesuffix("_2013").replace("_", "-")
    nair_as_reviewed(monkeypatch, name, (installer, "file_hash"))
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
