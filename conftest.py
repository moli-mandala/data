"""Keep archived source tests as provenance without collecting them where they lie.

The four legacy-pilot files were archived alongside their pilot importers. Their original
relative-path assumptions are invalid at the archival location. Current full-source
coverage is exercised by the corresponding tests/*_full_stage.py modules.

The others are pinned by checksum in the approval or freeze file of their package, so they
cannot be edited, and they were written for the moment before the source was installed.
tests/test_archived_source_tests.py runs every one of them, unchanged, in that state. Only the
two copies of the Irula test of source categories read a list of tags in the site's code that is
now cldf/tags.csv; tests/test_nair_irula_source_categories.py makes the same checks on today's list.
"""

import hashlib
import sys
from pathlib import Path

import form_source_keys
import pytest

ROOT = Path(__file__).resolve().parent

collect_ignore = [
    "data/other/forms/raw_data/bailey_bhalesi_1908/legacy-pilot/test_bailey_bhalesi_1908.py",
    "data/other/forms/raw_data/bailey_padari_1908/legacy-pilot/test_bailey_padari_1908.py",
    "data/other/forms/raw_data/grierson_malvi_rangri_1908/legacy-pilot/test_grierson_malvi_rangri_1908.py",
    "data/other/forms/raw_data/grierson_suketi_1916/legacy-pilot/test_grierson_suketi_1916.py",
    "data/other/forms/raw_data/grierson_kolami_basim_1906/installation/test_transaction_core.py",
    "data/other/forms/raw_data/grierson_kolami_basim_1906/metadata-profile-proposal/profile-fixture/test_preliminary_profile.py",
    "data/other/forms/raw_data/grierson_kui_1906/installer-review/test_installer_preflight.py",
    "data/other/forms/raw_data/nair_irula_2013/installation/test_installer.py",
    "data/other/forms/raw_data/nair_irula_2013/revision1-before-metadata-refinement/test_source_categories.py",
    "data/other/forms/raw_data/nair_irula_2013/test_source_categories.py",
    "data/other/forms/raw_data/nair_malaveda_2013/installation/test_installer.py",
    "data/other/forms/raw_data/nair_mannan_2013/installation/test_installer.py",
    "data/other/forms/raw_data/nair_mannan_2013/revision1/test_nair_mannan_proposal.py",
    "data/other/forms/raw_data/nair_muduga_2013/source-stage/test_nair_muduga_installer.py",
    "data/other/forms/raw_data/nair_muduga_2013/source-stage/test_nair_muduga_source.py",
    "data/other/forms/raw_data/nair_mullu_kurumba_2013/installation/test_installer.py",
    "data/other/forms/raw_data/nair_mullu_kurumba_2013/revision1/test_nair_mullu_kurumba_proposal.py",
]


def pytest_configure():
    form_source_keys.refresh()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pytest_collectstart(collector):
    """Let a raw_data test import the modules beside it by bare name.

    importlib import mode (needed because these packages reuse test basenames) does not put a
    test's own directory on sys.path. This does what the
    default mode did; tests/ is already covered by ``pythonpath`` in pyproject.toml.
    """
    if isinstance(collector, pytest.Module):
        directory = collector.path.parent
        if directory != ROOT / "tests" and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
