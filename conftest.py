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
import zlib
from pathlib import Path

import form_corrections
import form_source_keys
import large_tables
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


# Pinned as well, but run where they lie.
WORDS_AS_REVIEWED = {
    "data/other/forms/raw_data/nair_irula_2013/revision1-before-metadata-refinement/test_source.py",
    "data/other/forms/raw_data/nair_irula_2013/test_source.py",
}


@pytest.fixture(autouse=True)
def words_as_reviewed(request, monkeypatch):
    """Single words were corrected after the reviews: these tests see them as they were."""
    if request.path.relative_to(ROOT).as_posix() in WORDS_AS_REVIEWED:
        monkeypatch.setattr(form_corrections, "load", lambda *args: {})


def pytest_configure():
    """Write the tables that the repository holds packed or not at all, if they are missing."""
    large_tables.unpack()
    form_source_keys.write_if_outdated()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# The test files that take longest on GitHub, slowest first. `--part` deals them out one by one, so that
# the slowest do not meet in one part; the name of a file decides about all others. The list only keeps
# the parts even: nothing is lost when a file is missing here or has become fast.
SLOWEST = [
    "test_emeneau_brahui_1997", "test_cldf", "test_source_checklists", "test_singh_panjabi_1895",
    "test_sound_profiles", "test_molesworth_1857", "test_koshur_1932", "test_gwynn_telugu_1991",
    "test_western_surveys_2026", "test_abraham_monpa_2018", "test_raverty_pashto_1867", "test_carter_sinhala_1924",
    "test_sheth_rows", "test_manual_surveys_integration", "test_ssnp", "test_zoller_2023",
    "test_keed_2018", "test_manual_survey_etymologies", "test_callewaert_bhakti", "test_candrakanta_assamese_1987",
]


def part_of(name, parts):
    """The part, from 1 to `parts`, that runs the test file with this name."""
    if name in SLOWEST:
        turn, place = divmod(SLOWEST.index(name), parts)
        return parts - place if turn % 2 else place + 1  # there and back, like players choosing teams
    return zlib.crc32(name.encode()) % parts + 1


def one_part(text):
    """Read `2/4`, the second of four parts."""
    part, slash, parts = text.partition("/")
    if not (slash and part.isdecimal() and parts.isdecimal() and 1 <= int(part) <= int(parts)):
        raise pytest.UsageError(f"--part {text}: write it like 2/4, the second of four parts")
    return int(part), int(parts)


def pytest_addoption(parser):
    parser.addoption(
        "--part", metavar="K/N", type=one_part,
        help="run only the K-th of N parts of the test files; the N parts together run every file once",
    )


def pytest_ignore_collect(collection_path, config):
    part = config.getoption("--part")
    if part and collection_path.name.startswith("test_") and collection_path.suffix == ".py":
        if part_of(collection_path.stem, part[1]) != part[0]:
            return True
    return None  # `collect_ignore` decides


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
