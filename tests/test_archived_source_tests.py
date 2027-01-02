"""Run the tests that are kept, unchanged, inside reviewed source packages.

Several packages under data/other/forms/raw_data keep the exact test files that a review relied
on; their checksums are recorded in the approval or freeze file beside them, so they cannot be
edited. They were written for the moment just before the source was installed (no approval, no
receipt yet), or for another folder, and therefore cannot run where they are now. ``conftest.py``
leaves them out of the ordinary collection, and this module runs every one of them in a
reconstruction of the state they were written for. Nothing in the repository is written.
"""

import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import conftest

DATA = Path(__file__).resolve().parents[1]
RAW = Path("data/other/forms/raw_data")
# Written by a completed installation.
INSTALLED_STATE = ("root-acceptance.json", "installation-transaction.json", "installation-receipt.json")


def workspace(tmp_path, package):
    """A scratch ``data`` folder with the modules the installers import, and one source package."""
    data = tmp_path / "data"
    (data / RAW).mkdir(parents=True)
    (tmp_path / "tmp/jambu-next-source").mkdir(parents=True)
    # Everything that make_cldf and source_meta import, and the profiles they read.
    for module in (*DATA.glob("*.py"), *(DATA / "data").glob("*/*.py")):
        target = data / module.relative_to(DATA)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(module, target)
    (data / "conftest.py").unlink()
    (data / "cldf").mkdir()
    shutil.copytree(DATA / "conversion", data / "conversion")
    for name in ("cldf/languages.csv", "cldf/dialects.csv", "cldf/tags.csv", "cldf/sources.bib"):
        shutil.copy2(DATA / name, data / name)
    documents = (DATA / "sanskrit.txt", DATA / "SOURCE_INGESTION_CHECKLIST.md")
    for table in (*DATA.glob("*.tsv"), *documents, *(DATA / "data/other").glob("*.csv")):
        shutil.copy2(table, data / table.relative_to(DATA))
    # Single words were corrected after the reviews: these tests see them as they were.
    corrections = data / "data/other/form-corrections.csv"
    corrections.write_text(corrections.read_text(encoding="utf-8").partition("\n")[0] + "\n", encoding="utf-8")
    for settings in (DATA / "data/other/forms").glob("*.yaml"):
        shutil.copy2(settings, data / "data/other/forms" / settings.name)
    for table in (DATA / "data/other/forms").glob("*-muduga*.csv"):  # compared with Nair's Muduga
        shutil.copy2(table, data / "data/other/forms" / table.name)
    shutil.copytree(DATA / RAW / package, data / RAW / package, symlinks=True)
    return data


def run(data, test_file):
    report = data.parent / "report.xml"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(data),
         f"--junitxml={report}", str(test_file)],
        cwd=data, text=True, capture_output=True,
    )
    suite = ET.parse(report).getroot().find("testsuite") if report.exists() else None
    counts = {k: int(suite.get(k)) for k in ("tests", "failures", "errors", "skipped")} if suite is not None else None
    return counts, result.stdout[-6000:] + result.stderr[-2000:]


def all_passed(tests):
    return {"tests": tests, "failures": 0, "errors": 0, "skipped": 0}


def drop_absent_inputs(package):
    """Forget the pins of logs that were reviewed but never put into the repository.

    Returns their names. Every other pin stays, so a changed input still fails.
    """
    draft = package / "installation/root-acceptance-draft.json"
    approval = json.loads(draft.read_text())
    absent = [name for name in approval["files"] if not (package / name).exists()]
    for name in absent:
        del approval["files"][name]
    draft.write_text(json.dumps(approval))
    return absent


@pytest.mark.parametrize(
    "package,tests,absent",
    [
        ("nair_mannan_2013", 7, []),
        ("nair_malaveda_2013", 7, []),
        ("nair_mullu_kurumba_2013", 8, ["focused-tests.log"]),
        ("nair_irula_2013", 8, ["installation/installer-tests.log"]),
        ("grierson_kolami_basim_1906", 8, []),
    ],
)
def test_installer_transactions_before_installation(tmp_path, package, tests, absent):
    data = workspace(tmp_path, package)
    here = data / RAW / package
    approval = json.loads((here / "installation/root-acceptance.json").read_text())
    # Put back what the installation replaced (the shared registries and the bibliography, whose
    # earlier bytes it kept) and take away what it added, which has no earlier checksum.
    for name, checksum in approval["canonical_baselines"].items():
        (data / name).unlink(missing_ok=True)
        if checksum is not None:
            earlier = next(p for p in (here / "installation/baselines").iterdir() if conftest.sha256(p) == checksum)
            shutil.copy2(earlier, data / name)
    for name in INSTALLED_STATE:
        (here / "installation" / name).unlink()
    shutil.rmtree(here / "installation/baselines", ignore_errors=True)
    if package == "grierson_kolami_basim_1906":
        test_file = here / "installation/test_transaction_core.py"
    else:
        assert drop_absent_inputs(here) == absent
        test_file = here / "installation/test_installer.py"
    counts, output = run(data, test_file)
    assert counts == all_passed(tests), output


def test_kui_installer_preflight_on_the_installer_it_reviewed(tmp_path):
    data = workspace(tmp_path, "grierson_kui_1906")
    here = data / RAW / "grierson_kui_1906"
    review = json.loads((here / "installer-review/independent-installer-review.json").read_text())
    reviewed = here / "source-printed-amd-addendum/historical-import_source.py"
    pin = review["sha256"]["data/data/other/forms/raw_data/grierson_kui_1906/import_source.py"]
    assert conftest.sha256(reviewed) == pin
    shutil.copy2(reviewed, here / "import_source.py")
    counts, output = run(data, here / "installer-review/test_installer_preflight.py")
    assert counts == all_passed(18), output


@pytest.mark.parametrize(
    "package,revision,name,tests",
    [
        ("nair_mannan_2013", "revision1", "test_nair_mannan_proposal.py", 4),
        ("nair_mullu_kurumba_2013", "revision1", "test_nair_mullu_kurumba_proposal.py", 4),
        ("nair_muduga_2013", "source-stage", "test_nair_muduga_source.py", 6),
        ("nair_muduga_2013", "source-stage", "test_nair_muduga_installer.py", 10),
    ],
)
def test_reviewed_proposals_from_the_tests_folder(tmp_path, package, revision, name, tests):
    data = workspace(tmp_path, package)
    here = data / RAW / package
    if revision.startswith("revision"):
        # The archived files took the package's place when the review was made.
        shutil.copytree(here / revision, here, dirs_exist_ok=True)
    (data / "tests").mkdir()
    shutil.copy2(here / revision / name, data / "tests" / name)
    counts, output = run(data, data / "tests" / name)
    assert counts == all_passed(tests), output


def test_kolami_preliminary_profile_on_the_census_it_read(tmp_path):
    """The fixture is kept with its old pins on purpose; input-drift-notice.json beside it says why."""
    data = workspace(tmp_path, "grierson_kolami_basim_1906")
    here = data / RAW / "grierson_kolami_basim_1906"
    fixture = here / "metadata-profile-proposal/profile-fixture"
    earlier = here / "outside-review/scope-decisions-before-original-closure.json"
    pin = json.loads((fixture / "input-drift-notice.json").read_text())["fixture_pinned_sha256"]
    assert conftest.sha256(earlier) == pin
    shutil.copy2(earlier, here / "outside-review/scope-decisions.json")
    counts, output = run(data, fixture / "test_preliminary_profile.py")
    assert counts == all_passed(3), output


def test_every_archived_test_file_is_run_here_or_covered_by_a_full_stage_module():
    """No file may drop out of the ordinary run without a replacement."""
    text = Path(__file__).read_text()
    for name in conftest.collect_ignore:
        path = DATA / name
        assert path.exists(), name
        if "legacy-pilot" in name:
            source = path.stem.rsplit("_", 1)[0]
            assert (DATA / "tests" / f"{source}_full_stage.py").exists(), name
        elif path.name == "test_source_categories.py":
            assert (DATA / "tests/test_nair_irula_source_categories.py").exists()
        else:
            assert path.name in text, name
