"""Compare certification seed sets with one fixed MDN and matched evaluation starts."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from core.state import MotivationalState, Stimulus
from integration.lander.complete import populate
from integration.lander.evaluation.evidence import make_environment
from integration.lander.motivation.contextual import ContextualModel
from integration.lander.motivation.motives import project
from integration.lander.repository.persistence import atomic_write_json
from integration.lander.repository.storage import CertifiedRepository
from integration.lander.runtime.coordinator import Coordinator
from integration.lander.shared.contracts import MeasurementContract, file_digest
from integration.lander.shared.vendor import PROJECT_ROOT, SUBREP, source_revision
from integration.lander.skills.registry import controlled_registry

SELECTORS = ("subrep_filter_then_magus", "subrep_selects")
CERTIFICATION = {"original": tuple(range(42, 47)), "expanded": tuple(range(3000, 3050))}
EVALUATION = {"regression": tuple(range(20000, 20100)), "fresh": tuple(range(21000, 21100))}
EPSILON = 5.


def evaluate(repo, env, model, selector, seeds, trace):
    """Execute each ordinary choice through the live coordinator and record outcomes."""
    host = Coordinator(repo, epsilon=EPSILON, selector=selector, contextual_model=model, trace_path=trace)
    actions = [candidate.action for candidate in repo.registry.candidates]
    stimulus = Stimulus(.2, .5, .5, .2)
    rows = []
    eligible_counts = Counter()
    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        decision = host.select(observation, stimulus, actions)
        eligible_counts.update(a.id for a in decision.eligible_actions)
        if decision.selection is None:
            rows.append({"seed": seed, "stop": decision.recovery.reason,
                         "weight_coverage_failure": decision.weight_coverage_failure})
            continue
        execution, stimulus = host.execute(decision.selection, env, observation, seed)
        outcome = execution["outcome"]
        rows.append({"seed": seed, "skill_id": execution["skill_id"],
                     "weights": list(decision.selection.geometry.weights),
                     "landed": outcome["landing_success"], "crashed": outcome["crashed"],
                     "payoff": outcome["payoff"], "objectives": outcome["objectives"]})
    host.flush_traces()
    return {
        "trace": trace.name, "decisions": len(seeds), "rows": rows, "eligible_counts": dict(eligible_counts),
        "selections": dict(Counter(row["skill_id"] for row in rows if "skill_id" in row)),
        "stops": dict(Counter(row["stop"] for row in rows if "stop" in row)),
        "landings": sum(row.get("landed", False) for row in rows),
        "crashes": sum(row.get("crashed", False) for row in rows),
        "timed_out": sum("landed" in row and not row["landed"] and not row["crashed"] for row in rows),
    }


def run(reference, output):
    reference = reference.resolve()
    source = json.loads((reference / "report.json").read_text())
    source_checkpoint = reference / "mdn.pt"
    model_digest = file_digest(source_checkpoint)
    if source["model_digest"] != model_digest:
        raise ValueError("reference checkpoint does not match its report")
    base_contract = MeasurementContract(**source["contract"])
    if base_contract.seeds != CERTIFICATION["original"] or tuple(source["evaluation_seeds"]) != EVALUATION["regression"]:
        raise ValueError("reference report must use the original certification and regression starts")
    metadata = source["model_validation"]
    used_for_model = set(metadata["train_seeds"]) | set(metadata["validation_seeds"])
    new_partitions = [set(seeds) for seeds in (*EVALUATION.values(), CERTIFICATION["expanded"])]
    excluded = used_for_model | set(base_contract.seeds)
    for seeds in new_partitions:
        if seeds & excluded:
            raise ValueError("expanded certification and evaluation starts must be disjoint")
        excluded |= seeds

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("use an empty output directory")
    checkpoint = output / "mdn.pt"
    shutil.copyfile(source_checkpoint, checkpoint)
    plan = {"source_report": str(reference / "report.json"), "checkpoint_sha256": model_digest,
            "certification_seeds": CERTIFICATION, "evaluation_seeds": EVALUATION, "epsilon": EPSILON,
            "measurement": asdict(base_contract), "selectors": SELECTORS,
            "source_revisions": {"host_base": source_revision(PROJECT_ROOT), "subrep": source_revision(SUBREP)}}
    atomic_write_json(output / "plan.json", plan)

    torch.set_num_threads(1)
    registry = controlled_registry(extended=True)
    env = make_environment(base_contract)
    results = {}
    try:
        for arm, seeds in CERTIFICATION.items():
            contract = replace(base_contract, seeds=seeds)
            model = ContextualModel(checkpoint, contract, weight_owner="metamo", fallback="error")
            state = MotivationalState(np.full(8, .5), np.full(6, .5))
            context = model.geometry(project(state, Stimulus(.2, .5, .5, .2), EPSILON))
            regions = {}
            for region, geometry, active_model in (("global", None, None), ("contextual", context, model)):
                repo = CertifiedRepository(output / arm / region, registry, contract)
                admissions = populate(repo, env, geometry)
                regions[region] = {"admissions": admissions, "ready_ids": repo.verify_ready(), "evaluations": {}}
                for group, evaluation_seeds in EVALUATION.items():
                    runs = regions[region]["evaluations"][group] = {}
                    for selector in SELECTORS:
                        trace = output / f"{arm}-{region}-{group}-{selector}.jsonl"
                        runs[selector] = evaluate(repo, env, active_model, selector, evaluation_seeds, trace)
                        print(arm, region, group, selector, runs[selector]["selections"], flush=True)
            results[arm] = regions
            atomic_write_json(output / f"{arm}.json", regions)
    finally:
        env.close()

    report = {"plan": plan, "results": results}
    atomic_write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="completed 100-start reference run directory")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    args = parser.parse_args()
    run(args.reference, args.output.resolve())


if __name__ == "__main__":
    main()
