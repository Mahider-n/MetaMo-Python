"""Configure test selection without replacing production scoring or version checks."""
from importlib.metadata import PackageNotFoundError, version

import pytest

from integration.lander.shared.contracts import MeasurementContract


def pytest_addoption(parser):
    """Expose the opt-in flag for tests that run the actual simulator."""
    parser.addoption("--run-pipeline", action="store_true",
                     help="also run the slow tests that use the real simulator and the real pilot policy")


def pytest_configure(config):
    """Register simulator tests and always include skip reasons in the summary."""
    config.addinivalue_line("markers", "pipeline: slow end-to-end test on the real simulator (needs --run-pipeline)")
    chars = config.option.reportchars or ""
    if "s" not in chars and "A" not in chars:
        config.option.reportchars = chars + "s"


def pytest_collection_modifyitems(config, items):
    """Skip simulator tests unless their explicit execution flag is supplied."""
    if config.getoption("--run-pipeline"):
        return
    skip = pytest.mark.skip(reason="slow end-to-end test; pass --run-pipeline to run it")
    for item in items:
        if "pipeline" in item.keywords:
            item.add_marker(skip)


def simulator_requirement_issues():
    """Describe missing or incompatible simulator packages without altering metadata."""
    contract = MeasurementContract()
    pins = {"mo-gymnasium": contract.mo_gymnasium_version,
            "gymnasium": contract.gymnasium_version,
            "box2d-py": contract.box2d_version}
    issues = []
    for package, expected in pins.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            issues.append(f"{package} is missing (requires {expected})")
            continue
        if installed != expected:
            issues.append(f"{package} requires {expected}, installed {installed}")
    return issues


@pytest.fixture(scope="session")
def require_supported_simulator():
    """Skip simulator-dependent tests when real versions do not match the contract."""
    issues = simulator_requirement_issues()
    if issues:
        pytest.skip("Unsupported simulator stack: " + "; ".join(issues)
                    + ". Install requirements-lander.txt in the documented Python 3.12 environment.")
