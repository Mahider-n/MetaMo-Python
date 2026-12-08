"""Compare MAGUS and SubRep with the same per-start certification protocol."""

import argparse
import json
from pathlib import Path

import torch

from integration.lander.evaluation.evidence import make_environment
from integration.lander.evaluation.subrep_per_start import (
    Flights, HELD_OUT_OFFSET, compare_ranker_steps, evaluate_arm, summarize,
)
from integration.lander.motivation.contextual import ContextualModel
from integration.lander.repository.persistence import atomic_write_json
from integration.lander.shared.contracts import MeasurementContract, file_digest
from integration.lander.skills.registry import controlled_registry


def run(reference, output):
    report_path = reference / "report.json"
    source = json.loads(report_path.read_text())
    if source["implementation"] != "subrep-per-start":
        raise ValueError("reference must be a completed SubRep per-start run")
    checkpoint = reference / "mdn.pt"
    if file_digest(checkpoint) != source["model_digest"]:
        raise ValueError("reference MDN differs from the original run")
    contract = MeasurementContract(**source["contract"])
    seeds = source["evaluation_seeds"]
    legacy_pds_only = source["evaluation"]["settings"]["gates"] == "pds_full_simplex"
    if [seed + HELD_OUT_OFFSET for seed in seeds] != source["held_out_execution_seeds"]:
        raise ValueError("reference used a different held-out seed mapping")
    registry = controlled_registry(extended=True)
    artifacts = {candidate.skill_id: candidate.artifact_digest for candidate in registry.candidates}
    if artifacts != source["candidate_artifacts"]:
        raise ValueError("controller artifacts differ from the reference run")
    model = ContextualModel(checkpoint, contract)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use an empty output directory")

    torch.set_num_threads(1)
    env = make_environment(contract)
    outcomes = {}
    try:
        flights = Flights(env, registry, contract)
        evidence = {seed: [flights.evidence(seed, skill) for skill in flights.candidates] for seed in seeds}
        for mode, offset in (("same_seed", 0), ("held_out", HELD_OUT_OFFSET)):
            previous = json.loads((reference / f"{mode}.json").read_text())
            if legacy_pds_only:
                # Earlier runs saved the CDS result separately from the PDS admission.
                for rows in previous.values():
                    for step in rows:
                        for verdict in step["verdicts"].values():
                            gate = "CDS" if verdict["cds"] else "PDS"
                            verdict["admission_gate"] = gate if verdict["admitted"] else None
            steps = {"ppo": evaluate_arm("ppo", seeds, offset, flights, model, evidence)}
            comparisons = {}
            for arm in ("adaptive", "fixed"):
                subrep = evaluate_arm(arm, seeds, offset, flights, model, evidence)
                magus = evaluate_arm(arm, seeds, offset, flights, model, evidence, selector="magus")
                steps[f"subrep_{arm}"], steps[f"magus_{arm}"] = subrep, magus
                if subrep != previous[arm] or steps["ppo"] != previous["ppo"]:
                    raise RuntimeError(f"rerun did not reproduce the reference {mode}/{arm} outcomes")
                comparisons[arm] = compare_ranker_steps(subrep, magus)
            atomic_write_json(output / f"{mode}.json", steps)
            outcomes[mode] = {"arms": {arm: summarize(rows) for arm, rows in steps.items()},
                              "paired": comparisons, "reference_rerun_matches": True}
    finally:
        env.close()

    report = {"reference": str(report_path), "mdn_sha256": model.sha, "contract": source["contract"],
              "evaluation_seeds": seeds, "held_out_execution_seeds": source["held_out_execution_seeds"],
              "candidate_artifacts": artifacts, "modes": outcomes}
    atomic_write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
