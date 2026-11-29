"""Reject incomplete or failed regression evidence before generating delivery files."""
import json
import sys
from xml.etree import ElementTree as ET

import pytest

pytest.importorskip("docx")

from integration.scripts import build_delivery as delivery


REQUIRED = {finding[4] for finding in delivery.FINDINGS if finding[4].startswith("test_")}
ONE_REQUIRED = sorted(REQUIRED)[0]


def write_results(tmp_path, missing=(), skipped=(), failed=(), errors=0, optional_skip=False):
    """Write JUnit evidence containing the required audit names and requested outcomes."""
    names = sorted(REQUIRED - set(missing))
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", tests=str(len(names) + int(optional_skip)),
                          failures=str(len(failed)), errors=str(errors))
    for name in names:
        case = ET.SubElement(suite, "testcase", name=name)
        if name in skipped:
            ET.SubElement(case, "skipped", message="dependency unavailable")
        if name in failed:
            ET.SubElement(case, "failure", message="regression failed")
    if optional_skip:
        ET.SubElement(ET.SubElement(suite, "testcase", name="test_optional_pipeline"), "skipped")
    path = tmp_path / "tests.xml"
    ET.ElementTree(root).write(path)
    return path


def test_delivery_requires_passing_audit_cases_and_counts_only_passes(tmp_path):
    """Optional skips do not inflate the reported number of passing tests."""
    path = write_results(tmp_path, optional_skip=True)
    assert delivery.validate_test_evidence(path) == len(REQUIRED)


def test_delivery_rejects_missing_audit_case(tmp_path):
    """A green suite without a required regression cannot establish audit closure."""
    path = write_results(tmp_path, missing=(ONE_REQUIRED,))
    with pytest.raises(ValueError, match="Missing required regression tests"):
        delivery.validate_test_evidence(path)


def test_delivery_rejects_skipped_audit_case(tmp_path):
    """A required test name alone is insufficient when its result is skipped."""
    path = write_results(tmp_path, skipped=(ONE_REQUIRED,))
    with pytest.raises(ValueError, match="Required regression tests did not pass"):
        delivery.validate_test_evidence(path)


def test_delivery_rejects_failed_audit_case(tmp_path):
    """A failed regression prevents delivery publication."""
    path = write_results(tmp_path, failed=(ONE_REQUIRED,))
    with pytest.raises(ValueError, match="failures or errors"):
        delivery.validate_test_evidence(path)


def test_delivery_rejects_collection_error(tmp_path):
    """Suite-level collection errors cannot be hidden by otherwise passing cases."""
    path = write_results(tmp_path, errors=1)
    with pytest.raises(ValueError, match="failures or errors"):
        delivery.validate_test_evidence(path)


def test_delivery_validates_evidence_before_writing_output(tmp_path, monkeypatch):
    """Invalid JUnit input fails before any delivery directory is created."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({}))
    tests = write_results(tmp_path, missing=(ONE_REQUIRED,))
    monkeypatch.setattr(delivery, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_delivery.py", "--run", str(run), "--tests", str(tests)])
    with pytest.raises(SystemExit) as exc:
        delivery.main()
    assert exc.value.code == 2
    assert not (tmp_path / "integration/docs").exists()
