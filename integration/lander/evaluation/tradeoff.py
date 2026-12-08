"""Compare selectors at covered weights with a measured controller trade-off."""

from dataclasses import replace

import numpy as np

from core.state import Stimulus
from integration.lander.evaluation.evidence import collect
from integration.lander.evaluation.experiments import probe_selection
from integration.lander.motivation.motives import WeightOutsideSupport, project
from integration.lander.repository.storage import CertifiedRepository
from integration.lander.runtime.coordinator import Coordinator
from integration.lander.shared.vendor import SUBREP
from integration.lander.skills.registry import CandidateSkill, PolicyBinding, Registry


class CoastingPPO:
    """Skip 12% of PPO engine commands with a fresh seeded random stream."""

    def __init__(self, seed):
        from pilot.rl_pilot import RLPilot

        self.pilot = RLPilot.load(str(SUBREP / "models/pilot_ppo.pt"), map_location="cpu")
        self.rng = np.random.default_rng(seed)

    def __call__(self, observation):
        action = self.pilot.predict(observation, deterministic=True)
        return 0 if action and self.rng.random() < .12 else action


def coasting_ppo(seed):
    return CoastingPPO(seed)


def compare_tradeoff(output, source_repo, evaluation_env, observation, seed, model, admission_geometry):
    """Hold the observation, context and candidate pool fixed while changing weights."""
    pilot = source_repo.registry.by_skill("lander.ppo_deterministic.v1")
    idle = source_repo.registry.by_skill("lander.noop.v1")
    provider = "lander_tradeoff_probe_v1"
    loader = "ppo_coasting"
    artifacts = tuple(SUBREP / path for path in ("models/pilot_ppo.pt", "pilot/rl_pilot.py",
                                                "env/lunar_lander_wrapper.py", "env/skill_executor.py"))
    binding = PolicyBinding(coasting_ppo, artifacts, provider)
    # Keep PPO's illustrative goal correlations and raise its estimated risk for skipped firings.
    action = replace(pilot.action, id=f"lander.{loader}", risk_estimate=.3)
    coasting = CandidateSkill(f"{action.id}.v1", action, loader, binding.digest(), provider=provider)
    registry = Registry((idle, pilot, coasting), {loader: binding})
    contract = source_repo.contract
    candidates = (pilot, coasting)
    actions = [candidate.action for candidate in candidates]
    epsilon = admission_geometry.epsilon
    evidence = {candidate.skill_id: collect(evaluation_env, registry, candidate, contract) for candidate in candidates}

    stimulus = Stimulus(.2, .5, .5, .2)
    reference = Coordinator(source_repo, epsilon=epsilon)
    a = reference.bimonad.decision_context(reference.state_a, stimulus)
    b = reference.bimonad.decision_context(reference.state_b, stimulus)
    base = project(reference.bimonad.parallel_merge(a, b), stimulus, epsilon)
    try:
        caps = model.geometry(base).support_values
    except WeightOutsideSupport as exc:
        caps = exc.support_values
    low, high = 1 - caps[1], caps[0]
    safety_weights = (low + .9 * (high - low), low + .1 * (high - low))
    cases = {name: (safety, 1 - safety) for name, safety in zip(("safety_heavy", "fuel_heavy"), safety_weights)}

    results = {}
    for name, geometry, active_model in (("global", None, None), ("contextual", admission_geometry, model)):
        repo = CertifiedRepository(output / name, registry, contract)
        repo.set_baseline(source_repo.baseline)
        admissions = [repo.admit(candidate, evidence[candidate.skill_id], epsilon, geometry) for candidate in candidates]
        repo.save()
        repo.load()
        selections = {}
        for selector in ("subrep_filter_then_magus", "subrep_selects"):
            host = Coordinator(repo, epsilon=epsilon, selector=selector, contextual_model=active_model,
                               trace_path=output / f"{name}-{selector}.jsonl")
            selections[selector] = {}
            for case, weights in cases.items():
                host.weight_override = weights
                selections[selector][case] = probe_selection(host, observation, stimulus, actions)
            host.flush_traces()
        results[name] = {"admissions": admissions, "selections": selections}
    return {"observation_seed": seed, "certification_seeds": contract.seeds,
            "contextual_caps": caps, "point_weights": cases, "regions": results,
            "method": "Exploratory 12% seeded engine-command skipping, chosen on the certification seeds. "
                      "Repeated selection at one fixed context using shared covered weights."}
