"""Regression coverage for full-simplex certification order."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from integration.lander.evaluation.subrep_per_start import CandidateEvidence, PDSGate, certify


def test_per_start_tries_pds_only_after_cds_fails():
    records = [
        CandidateEvidence("cds", 5.0, 0.0, np.array([0.0, 1.0])),
        CandidateEvidence("pds", 5.0, 0.0, np.array([-3.0, 1.0])),
        CandidateEvidence("over_budget", 5.0, 0.0, np.array([-4.0, 1.0])),
        CandidateEvidence("below_payoff_floor", -1.0, 10.0, np.array([0.0, 1.0])),
    ]
    model = SimpleNamespace(model=SimpleNamespace(
        forward_inference=lambda context: (torch.ones(2), torch.ones(2)),
    ))
    geometry = SimpleNamespace(context=[0.5] * 18, weights=(0.5, 0.5))

    with patch.object(PDSGate, "admit", autospec=True, side_effect=PDSGate.admit) as pds:
        verdicts, _ = certify(records, tolerance=3.0, model=model, geometry=geometry, alpha=0.1)

    assert {name: row["admission_gate"] for name, row in verdicts.items()} == {
        "cds": "CDS", "pds": "PDS", "over_budget": None, "below_payoff_floor": None,
    }
    assert [name for name, row in verdicts.items() if row["admitted"]] == ["cds", "pds"]
    assert [tuple(call.args[2]) for call in pds.call_args_list] == [(-3.0, 1.0), (-4.0, 1.0)]
