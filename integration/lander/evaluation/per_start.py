"""Compare per-start and grouped SubRep certification with the existing MetaMo rankers."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from category.bimonad import MetaMoPseudoBimonad
from core.config import NUM_GOALS, NUM_MODULATORS
from core.state import MotivationalState, Stimulus
from dynamics.coherence import blend_states
from integration.lander.complete import populate
from integration.lander.evaluation.evidence import collect, make_environment, rollout, summarize
from integration.lander.repository.persistence import atomic_write_json
from integration.lander.repository.storage import CertifiedRepository
from integration.lander.runtime.coordinator import Coordinator, outcome_stimulus
from integration.lander.shared.contracts import MeasurementContract, file_digest
from integration.lander.shared.vendor import PROJECT_ROOT, SUBREP, source_revision
from integration.lander.skills.registry import controlled_registry
from magus.decision import MagusDecision
from openpsi.appraisal import OpenPsiAppraisal


SAME_START_SEEDS = tuple(range(5000, 5050))
CALIBRATION_SEEDS = tuple(range(3000, 3100))
HELD_OUT_SEEDS = tuple(range(15000, 15050))
SELECTORS = ("subrep_filter_then_magus", "subrep_selects")
EPSILON = 5.0
PILOT_ID = "lander.ppo_deterministic.v1"


def build_calibration_repositories(env, registry, contract, output):
    """Fit the split using initial observations and share calibration flights with the pooled control."""
    horizontal_speeds = {seed: abs(float(env.reset(seed=seed)[0][2])) for seed in contract.seeds}
    threshold = median(horizontal_speeds.values())
    groups = {
        "lower_speed": tuple(seed for seed, speed in horizontal_speeds.items() if speed <= threshold),
        "higher_speed": tuple(seed for seed, speed in horizontal_speeds.items() if speed > threshold),
        "pooled": contract.seeds,
    }
    repos = {name: CertifiedRepository(output / name, registry, replace(contract, seeds=seeds))
             for name, seeds in groups.items()}
    admissions = {name: [] for name in groups}
    for candidate in sorted(registry.candidates, key=lambda candidate: candidate.loader != "noop"):
        evidence = collect(env, registry, candidate, contract)
        episodes_by_seed = {row["seed"]: row for row in evidence["episodes"]}
        for name, repo in repos.items():
            episodes = [episodes_by_seed[seed] for seed in repo.contract.seeds]
            subset = {"contract": asdict(repo.contract), "behavior": candidate.metadata(),
                      "episodes": episodes, **summarize(episodes)}
            if candidate.loader == "noop":
                repo.set_baseline(subset)
            admissions[name].append(repo.admit(candidate, subset, EPSILON))
    for repo in repos.values():
        repo.save()
        repo.load()
    return repos, threshold, horizontal_speeds, admissions


def observed_outcome(skill_id, outcome):
    return {"skill_id": skill_id, **{key: outcome[key] for key in
            ("landing_success", "crashed", "stop_reason", "payoff", "objectives", "steps")}}


def compare_selectors(env, repo, observation, seed, state, stimulus, traces, arm):
    """Give both rankers the same state, stimulus and verified candidate set."""
    actions = [candidate.action for candidate in repo.registry.candidates]
    decisions = {}
    for selector in SELECTORS:
        host = Coordinator(repo, state_a=state.copy(), state_b=state.copy(), epsilon=EPSILON,
                           selector=selector, trace_path=traces / f"{arm}-{selector}.jsonl",
                           deadline_mode="cooperative")
        decisions[selector] = host, host.select(observation, stimulus, actions)
    left, right = (decisions[selector][1] for selector in SELECTORS)
    eligible = [action.id for action in left.eligible_actions]
    if eligible != [action.id for action in right.eligible_actions] or left.rejected != right.rejected:
        raise RuntimeError(f"rankers received different eligibility on seed {seed}")
    if left.selection and right.selection and left.selection.geometry != right.selection.geometry:
        raise RuntimeError(f"rankers received different motive geometry on seed {seed}")
    rows = {}
    for selector, (host, decision) in decisions.items():
        if decision.selection is None:
            host.flush_traces()
            rows[selector] = {"stop_reason": decision.recovery.reason}
            continue
        replay_observation, _ = env.reset(seed=seed)
        if replay_observation.tolist() != observation.tolist():
            raise RuntimeError(f"reset did not reproduce evaluation start {seed}")
        execution, _ = host.execute(decision.selection, env, replay_observation, seed)
        rows[selector] = {**observed_outcome(execution["skill_id"], execution["outcome"]),
                          "weights": list(decision.selection.geometry.weights)}
    return {"eligible": eligible, "outcomes": rows}


def summarize_arm(rows, arm):
    """Compare each ranker's selected flights to the paired deterministic PPO flights."""
    summary = {}
    for selector in (*SELECTORS, "deterministic_ppo"):
        results = [(row["baseline"] if selector == "deterministic_ppo"
                    else row[arm]["outcomes"][selector], row["baseline"]) for row in rows]
        paired = [(flight, base) for flight, base in results if "skill_id" in flight]
        differences = [flight["payoff"] - base["payoff"] for flight, base in paired]
        summary[selector] = {
            "selections": dict(Counter(flight["skill_id"] for flight, _ in paired)),
            "landings": sum(flight["landing_success"] for flight, _ in paired),
            "crashes": sum(flight["crashed"] for flight, _ in paired),
            "timeouts": sum(flight["stop_reason"] in ("truncated", "max_steps") for flight, _ in paired),
            "stops": dict(Counter(flight["stop_reason"] for flight, _ in results if "skill_id" not in flight)),
            "mean_payoff": mean(flight["payoff"] for flight, _ in paired) if paired else None,
            "mean_fuel_cost": mean(-flight["objectives"][1] for flight, _ in paired) if paired else None,
            "paired_payoff_difference": mean(differences) if differences else None,
            "paired_payoff_wins": sum(gap > 0 for gap in differences),
            "paired_payoff_losses": sum(gap < 0 for gap in differences),
        }
    return summary


def evaluate(env, registry, contract, seeds, output, calibration=None):
    """Use a common motivation history driven by the deterministic reference pilot."""
    pilot = registry.by_skill(PILOT_ID)
    bimonad = MetaMoPseudoBimonad(OpenPsiAppraisal(), MagusDecision())
    state = MotivationalState(np.full(NUM_GOALS, .5), np.full(NUM_MODULATORS, .5))
    stimulus = Stimulus(.2, .5, .5, .2)
    rows = []
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        row = {"seed": seed, "initial_observation": observation.tolist(), "stimulus": asdict(stimulus),
               "shared_state": {"G": state.G.tolist(), "M": state.M.tolist()}}
        if calibration is None:
            repo = CertifiedRepository(output / "per_start" / str(seed), registry, replace(contract, seeds=(seed,)))
            row["admissions"] = populate(repo, env)
            row["per_start"] = compare_selectors(env, repo, observation, seed, state, stimulus, output, "per_start")
        else:
            repos, threshold = calibration
            group = "lower_speed" if abs(float(observation[2])) <= threshold else "higher_speed"
            row["group"] = group
            for arm, repo in (("pooled", repos["pooled"]), ("grouped", repos[group])):
                row[arm] = compare_selectors(env, repo, observation, seed, state, stimulus, output, arm)
        baseline = rollout(env, registry.policy(pilot, seed), contract, seed)
        row["baseline"] = observed_outcome(pilot.skill_id, baseline)
        context = bimonad.decision_context(state, stimulus)
        state = blend_states(state, bimonad.transition_selected(context, pilot.action))
        stimulus = outcome_stimulus(baseline)
        rows.append(row)
    return rows


def run(reference, output):
    reference_report = reference.resolve() / "report.json"
    reference_data = json.loads(reference_report.read_text())
    contract = MeasurementContract(**reference_data["contract"])
    reserved = set(contract.seeds)
    for key in ("train_seeds", "validation_seeds"):
        reserved.update(reference_data["model_validation"][key])
    for seeds in (SAME_START_SEEDS, CALIBRATION_SEEDS, HELD_OUT_SEEDS):
        if reserved.intersection(seeds):
            raise ValueError("certification, model and evaluation seed partitions must be disjoint")
        reserved.update(seeds)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use an empty output directory")
    registry = controlled_registry(extended=True)
    plan = {
        "reference_report": str(reference_report), "measurement": asdict(contract),
        "candidate_artifacts": {candidate.skill_id: candidate.artifact_digest for candidate in registry.candidates},
        "epsilon": EPSILON, "admission_geometry": "FULL_SIMPLEX",
        "motivation": "Shared MetaMo state advanced by the deterministic PPO reference outcome after each start.",
        "group_rule": "Split at the calibration median absolute horizontal velocity from initial observation index 2.",
        "same_start_seeds": SAME_START_SEEDS, "calibration_seeds": CALIBRATION_SEEDS,
        "held_out_seeds": HELD_OUT_SEEDS,
        "source_revisions": {"host_base": source_revision(PROJECT_ROOT), "subrep": source_revision(SUBREP)},
        "evaluation_source_digest": file_digest(Path(__file__)),
    }
    atomic_write_json(output / "plan.json", plan)
    torch.set_num_threads(1)
    env = make_environment(contract)
    try:
        print("Running same-start certification and evaluation", flush=True)
        same_start = evaluate(env, registry, contract, SAME_START_SEEDS, output)
        atomic_write_json(output / "same_start.json", same_start)
        print("Building pooled and observation-grouped calibration certificates", flush=True)
        calibration_contract = replace(contract, seeds=CALIBRATION_SEEDS)
        repos, threshold, speeds, admissions = build_calibration_repositories(
            env, registry, calibration_contract, output / "calibration")
        atomic_write_json(output / "calibration.json", {
            "threshold": threshold, "horizontal_speeds": speeds, "admissions": admissions,
            "seeds": {name: repo.contract.seeds for name, repo in repos.items()},
        })
        print("Evaluating on held-out starts", flush=True)
        held_out = evaluate(env, registry, contract, HELD_OUT_SEEDS, output, (repos, threshold))
        atomic_write_json(output / "held_out.json", held_out)
    finally:
        env.close()
    results = {"same_start": summarize_arm(same_start, "per_start"),
               "held_out_pooled": summarize_arm(held_out, "pooled"),
               "held_out_grouped": summarize_arm(held_out, "grouped")}
    report = {"plan": plan, "group_threshold": threshold, "held_out_groups": dict(Counter(r["group"] for r in held_out)),
              "results": results}
    atomic_write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("artifacts/metamo-matched-config"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.output.resolve())


if __name__ == "__main__":
    main()
