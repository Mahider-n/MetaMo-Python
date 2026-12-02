"""Check simulator eligibility without changing production package metadata."""
from importlib.metadata import PackageNotFoundError

import pytest

from integration.lander.evaluation import evidence
from integration.lander.shared.contracts import MeasurementContract
from integration.tests import conftest as setup


@pytest.fixture
def simulator_pins():
    """Return the simulator versions declared by the real measurement contract."""
    contract = MeasurementContract()
    return {"mo-gymnasium": contract.mo_gymnasium_version,
            "gymnasium": contract.gymnasium_version,
            "box2d-py": contract.box2d_version}


def test_supported_versions_need_no_skip(simulator_pins, monkeypatch):
    """The documented simulator stack passes the test prerequisite check."""
    monkeypatch.setattr(setup, "version", simulator_pins.__getitem__)
    assert setup.simulator_requirement_issues() == []


@pytest.mark.parametrize("package", ["mo-gymnasium", "gymnasium", "box2d-py"])
def test_unsupported_version_is_reported_without_replacing_production_check(simulator_pins, monkeypatch, package):
    """A mismatched test prerequisite leaves the production version reader intact."""
    production_version = evidence.version
    monkeypatch.setattr(setup, "version", lambda name: "99.0.0" if name == package else simulator_pins[name])
    assert setup.simulator_requirement_issues() == [
        f"{package} requires {simulator_pins[package]}, installed 99.0.0"]
    assert evidence.version is production_version


def test_missing_simulator_package_is_reported(simulator_pins, monkeypatch):
    """An absent simulator dependency produces an actionable skip reason."""
    def installed(name):
        """Model an installation with Box2D missing and the other packages pinned."""
        if name == "box2d-py":
            raise PackageNotFoundError(name)
        return simulator_pins[name]

    monkeypatch.setattr(setup, "version", installed)
    assert setup.simulator_requirement_issues() == [
        f"box2d-py is missing (requires {simulator_pins['box2d-py']})"]
