"""Complete document workflow: python -m integration.lander.complete --output ..."""
import argparse
from dataclasses import asdict
from importlib.metadata import distributions
import json
from pathlib import Path
import subprocess
import sys
from core.state import MotivationalState, Stimulus
import numpy as np
from integration.lander.shared.contracts import BoundaryError, MeasurementContract, file_digest
from integration.lander.motivation.contextual import ContextualModel, train_checkpoint
from integration.lander.runtime.coordinator import Coordinator
from integration.lander.evaluation.evidence import collect, make_environment
from integration.lander.evaluation.experiments import evaluate_runtime, ratio, training_rows
from integration.lander.evaluation.tradeoff import compare_tradeoff
from integration.lander.motivation.motives import project
from integration.lander.runtime.recovery import approve_backup
from integration.lander.skills.registry import controlled_registry
from integration.lander.repository.storage import CertifiedRepository
from integration.lander.repository.persistence import write_json
from integration.lander.shared.vendor import PROJECT_ROOT, SUBREP, source_revision


def reproduce(output):
    """Run the upstream SubRep demonstration in a separate output directory.

    Verify matching certificate and library identities and label the native demo's
    stub MDN and unmatched baseline horizon separately from the integration run.
    """
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    model_link = output / "models/pilot_ppo.pt"
    if not model_link.exists():
        model_link.symlink_to(SUBREP / "models/pilot_ppo.pt")
    script = (
        "import json; from demo import run_full_pipeline as d; "
        "d.NUM_EPISODES=10; d.MAX_STEPS=200; d.BASELINE_EPISODES=20; "
        "result=d.run_pipeline(); "
        "open('result.json','w').write(json.dumps(result,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\\n')"
    )
    import os
    environment = {**os.environ, "PYTHONPATH": str(SUBREP)}
    with (output / "pipeline.log").open("w") as log:
        subprocess.run([sys.executable, "-c", script], cwd=output, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    from certification.metta_storage import CertificateStore
    store = CertificateStore()
    store.load_from_file(output / "data/certificates.metta")
    library = json.loads((output / "data/library.json").read_text())
    ids = sorted(c.skill_id for c in store.load_all())
    if ids != sorted(library["skills"]):
        raise BoundaryError("PERSISTENCE_CONFLICT", "upstream reproduction IDs differ")
    result = json.loads((output / "result.json").read_text())
    return {"configured_attempts": 10, "baseline_episodes": 20, "candidate_horizon": 200,
            "baseline_horizon": "environment termination (native demo behavior)",
            "baseline_seeds": list(range(42, 62)), "gamma": .99, "epsilon": 5,
            "mdn_source": "upstream explicit stub fallback; not the trained integration model",
            "identity_sets_equal": True, "certificate_ids": ids, "native_result": result,
            "comparison_note": "Separate historical-style reproduction; integration below uses matched baseline/candidate seeds and horizons"}


def populate(repo, env, geometry=None):
    """Collect matched evidence, attempt admission for every candidate, and reload.

    Use the supplied contextual geometry when present and a PDS allowance of five.
    Return the admission decisions, including recorded boundary failures.
    """
    registry = repo.registry
    baseline = next(c for c in registry.candidates if c.loader == "noop")
    repo.set_baseline(collect(env, registry, baseline, repo.contract))
    decisions = []
    for candidate in registry.candidates:
        try:
            decisions.append(repo.admit(candidate, collect(env, registry, candidate, repo.contract), 5., geometry))
        except BoundaryError as exc:
            repo.rejections.record(candidate, repo.contract, exc.code, detail=str(exc))
            decisions.append({"skill_id": candidate.skill_id, "admitted": False, "reason": exc.code})
    repo.save()
    repo.load()
    return decisions


def main(argv=None):
    """Train the local MDN and run the selected LunarLander evaluation.

    The integration protocol compares both selectors and exercises recovery.
    The SubRep per-start protocol compares adaptive and fixed signals with
    same-seed and held-out execution.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/complete-integration"))
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=MeasurementContract.gamma, help="rollout reward discount")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--training-torch-seed", type=int, default=17, help="MDN parameter initialization seed")
    parser.add_argument("--evaluation-seeds", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        default=(20000, 20099), help="inclusive range of operational episode seeds")
    parser.add_argument("--evaluation-protocol", choices=("integration", "subrep-per-start"), default="integration",
                        help="select the ordinary integration or the per-start SubRep evaluation")
    parser.add_argument("--ranker", choices=("subrep", "metamo", "both"),
                        help="final ranker for the evaluation (default: both for integration, SubRep for per-start)")
    parser.add_argument("--skip-reproduction", action="store_true", help="explicitly omit the separate historical-style demo")
    args = parser.parse_args(argv)
    train_seeds = tuple(range(0, 300))
    heldout_seeds = tuple(range(1000, 1100))
    first_seed, last_seed = args.evaluation_seeds
    if not 0 <= first_seed <= last_seed:
        parser.error("--evaluation-seeds requires a nonnegative, ordered seed range")
    if not 0 <= args.training_torch_seed < 2**64:
        parser.error("--training-torch-seed must be in [0, 2**64)")
    evaluation_seeds = tuple(range(first_seed, last_seed + 1))
    if set(train_seeds) & set(heldout_seeds):
        parser.error("MDN training and validation seeds must be disjoint")
    if set(evaluation_seeds) & (set(train_seeds) | set(heldout_seeds)):
        parser.error("operational evaluation seeds must be disjoint from MDN training and validation seeds")
    contract = MeasurementContract(horizon=args.horizon, gamma=args.gamma)
    per_start = args.evaluation_protocol == "subrep-per-start"
    ranker = args.ranker or ("subrep" if per_start else "both")
    if per_start:
        from integration.lander.evaluation.subrep_per_start import HELD_OUT_OFFSET, evaluate

        execution_seeds = tuple(seed + HELD_OUT_OFFSET for seed in evaluation_seeds)
        if set(execution_seeds) & (set(train_seeds) | set(heldout_seeds) | set(evaluation_seeds)):
            parser.error("held-out execution seeds must be disjoint from training, validation and certification seeds")
    output = args.output.resolve()
    if (output / "report.json").exists():
        parser.error("use a fresh output directory; completed evidence is immutable")
    if per_start and output.exists() and any(output.iterdir()):
        parser.error("use an empty output directory for per-start evaluation")
    output.mkdir(parents=True, exist_ok=True)
    registry = controlled_registry(extended=True)
    eval_env = make_environment(contract)
    operational = make_environment(contract)
    try:
        reproduction = None if args.skip_reproduction else reproduce(output / "reproduction")
        rows, raw = training_rows(eval_env, registry, contract, train_seeds + heldout_seeds)
        write_json(output / "training_evidence.json", raw)
        write_json(output / "dataset.json", rows)
        metadata = train_checkpoint(rows, contract, output / "mdn.pt", train_seeds, heldout_seeds,
                                    epochs=args.epochs, seed=args.training_torch_seed)
        write_json(output / "model_validation.json", metadata)
        model = ContextualModel(output / "mdn.pt", contract, weight_owner="metamo", fallback="error")
        if per_start:
            report = {
                "implementation": args.evaluation_protocol, "contract": asdict(contract),
                "source_revisions": {"host_base": source_revision(PROJECT_ROOT), "subrep": source_revision(SUBREP)},
                "reproduction": reproduction, "model_validation": metadata, "model_digest": model.sha,
                "evaluation_seeds": evaluation_seeds, "held_out_execution_seeds": execution_seeds,
                "candidate_artifacts": {candidate.skill_id: candidate.artifact_digest for candidate in registry.candidates},
                "python": sys.version, "dependencies": {d.metadata["Name"]: d.version for d in distributions()},
                "evaluation": evaluate(operational, registry, contract, model, evaluation_seeds, output, ranker=ranker),
            }
            write_json(output / "report.json", report)
            print(json.dumps({"report": str(output / "report.json"), "model_approved": metadata["approved"]}, indent=2))
            return report
        global_repo = CertifiedRepository(output / "global", registry, contract)
        contextual_repo = CertifiedRepository(output / "contextual", registry, contract)
        global_decisions = populate(global_repo, eval_env)
        state = MotivationalState(np.full(8, .5), np.full(6, .5))
        geometry = model.geometry(project(state, Stimulus(.2, .5, .5, .2), 5.))
        contextual_decisions = populate(contextual_repo, eval_env, geometry)
        backup_path = output / "backup_approval.json"
        try:
            backup_result = approve_backup(global_repo, "lander.ppo_deterministic.v1", backup_path)
        except BoundaryError as exc:
            backup_result = {"approved": False, "reason": str(exc)}
        rankers = {"metamo": ("subrep_filter_then_magus",), "subrep": ("subrep_selects",),
                   "both": ("subrep_filter_then_magus", "subrep_selects")}
        evaluations = []
        for repo, active_model, name in ((global_repo, None, "global"), (contextual_repo, model, "contextual")):
            for selector in rankers[ranker]:
                evaluations.append(evaluate_runtime(repo, eval_env, operational, active_model, selector,
                                                    evaluation_seeds, output / f"{name}-{selector}.jsonl"))
        probe_seed = evaluation_seeds[0]
        obs, _ = operational.reset(seed=probe_seed)
        tradeoff = compare_tradeoff(output / "tradeoff", global_repo, eval_env, obs, probe_seed, model, geometry)
        host = Coordinator(global_repo, backup_approval=backup_path if backup_path.exists() else None,
                           trace_path=output / "recovery.jsonl")
        obs, _ = operational.reset(seed=contract.seeds[0])
        empty = host.select(obs, Stimulus(0, 0, 0, 0), [])
        recovery_probe = {"decision": asdict(empty.recovery)}
        if empty.recovery.outcome == "backup":
            recovery_probe["execution"] = host.execute_recovery(empty.recovery, operational, obs, contract.seeds[0])[0]
        out_of_scope = host.select(np.full(8, 100.), Stimulus(0, 0, 0, 0), [])
        recovery_probe["outside_applicability"] = asdict(out_of_scope.recovery)
        budget_host = Coordinator(global_repo, decision_budget_seconds=1e-12)
        exhausted = budget_host.select(obs, Stimulus(0, 0, 0, 0), [])
        recovery_probe["budget_exhaustion_probe"] = asdict(exhausted.recovery)
        host.flush_traces()
        budget_host.flush_traces()
        entries = contextual_repo.scheduler.state["entries"]
        reevaluation = None
        if entries:
            entry = next(v for v in entries.values() if "random" in v["skill_id"])
            scheduler = contextual_repo.scheduler
            simulated_now = entry["last_failure"] + scheduler.config.cooldown_seconds + 1
            scheduler.clock = lambda: simulated_now
            candidate = registry.by_skill(entry["skill_id"])
            changed = model.geometry(project(state, Stimulus(.9, .2, .8, .7), 5.))
            request = scheduler.request(entry["key"], candidate, "context_change", changed.context_id, changed.context_id)
            dispatched = scheduler.dispatch(contextual_repo, eval_env, {changed.context_id: changed}, 5.)
            result = dispatched["result"]
            penalty_before = scheduler.penalty(entry)
            simulated_now += scheduler.config.half_life_seconds
            penalty_after = scheduler.penalty(entry)
            reevaluation = {"request": request, "result": result, "clock_mode": "deterministic scheduling-time audit",
                            "penalty_before": penalty_before, "penalty_after_one_half_life": penalty_after,
                            "admission_rate": ratio(int(result["admitted"]), 1)}
            contextual_repo.load()
            reevaluation["restart_attempts"] = contextual_repo.scheduler.state["entries"][entry["key"]]["attempts"]
        report = {"implementation": "audited_document_v2", "contract": asdict(contract),
                  "audit_fixes": ["exact_factory_identity", "suspension_all_paths", "decision_process_watchdog",
                                  "durable_retry_epochs", "decay_priority_dispatch", "exact_evaluated_backup_starts",
                                  "feedback_replacement_workflow", "expanded_validation_contracts"],
                  "source_revisions": {"subrep": source_revision(SUBREP),
                                       "host_base": source_revision(PROJECT_ROOT)},
                  "python": sys.version, "dependencies": {d.metadata["Name"]: d.version for d in distributions()},
                  "reproduction": reproduction, "model_validation": metadata, "model_digest": file_digest(output / "mdn.pt"),
                  "weight_owner": "metamo", "model_fallback": "error", "global_admissions": global_decisions,
                  "contextual_admissions": contextual_decisions,
                  "global_admission_rate": ratio(sum(d["admitted"] for d in global_decisions), len(global_decisions)),
                  "contextual_admission_rate": ratio(sum(d["admitted"] for d in contextual_decisions), len(contextual_decisions)),
                  "evaluation_seeds": list(evaluation_seeds),
                  "evaluations": evaluations, "selector_tradeoff_probe": tradeoff, "backup_approval": backup_result,
                  "recovery_probe": recovery_probe, "reevaluation": reevaluation,
                  "recovery_metrics": {"backup_use_rate": ratio(int(empty.recovery.outcome == "backup"), 2),
                                       "decision_budget_exhaustion_rate": ratio(int(exhausted.recovery.reason == "DECISION_BUDGET_EXHAUSTED"), 1),
                                       "probe_denominator_note": "two applicability probes and one separate forced deadline probe"},
                  "scheduler_metrics": {
                      "completed_reevaluations": sum(e["event"] == "attempt_completed" for e in contextual_repo.scheduler.state["events"]),
                      "retry_budget_exhaustion": ratio(sum(e["event"] == "budget_exhausted" for e in contextual_repo.scheduler.state["events"]),
                                                       sum(e["event"] == "attempt_completed" for e in contextual_repo.scheduler.state["events"]))},
                  "global_ready_ids": global_repo.verify_ready(), "contextual_ready_ids": contextual_repo.verify_ready(),
                  "limitations": ["Finite-seed functional evaluation, not universal safety or performance evidence",
                                  "MDN distills a declared motive/support rule; no claim of candidate-conditioned outcome learning",
                                  "Two measured objectives do not calibrate eight predicted goal effects",
                                  "Linux process watchdog bounds decision waiting; OS scheduling/IPC overhead is measured, not hard real time",
                                  "Backup restricted to exact evaluated seed/start pairs; no midflight or expanded-envelope approval",
                                  "Motivations held fixed inside atomic rollouts; both subsystems measured at each boundary",
                                  "Single writer per repository; policy rollout cancellation remains cooperative"]}
        write_json(output / "report.json", report)
        print(json.dumps({"report": str(output / "report.json"), "model_approved": metadata["approved"],
                          "global_certificates": len(report["global_ready_ids"]), "contextual_certificates": len(report["contextual_ready_ids"])}, indent=2))
        return report
    finally:
        eval_env.close()
        operational.close()


if __name__ == "__main__":
    main()
