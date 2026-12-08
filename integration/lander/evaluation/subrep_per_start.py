"""Evaluate MetaMo with per-start certification and SubRep ranking."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from statistics import mean

import numpy as np
import torch

from category.bimonad import MetaMoPseudoBimonad
from core.config import M_APPROACH, M_SECURING, M_THRESHOLD, NUM_MODULATORS
from core.state import MotivationalState, Stimulus
from integration.lander.evaluation.evidence import rollout
from integration.lander.motivation.motives import project
from integration.lander.repository.persistence import atomic_write_json
from integration.lander.shared.vendor import enable_subrep
from magus.decision import MagusDecision
from openpsi.appraisal import OpenPsiAppraisal

enable_subrep()
from baseline.improvement_calculator import ImprovementCalculator
from certification.cds_test import CDSGate
from certification.cvar_test import CVaRGate
from certification.pds_test import PDSGate
from library.skill_selector import score_skill_entry, select_best_skill_entry


HELD_OUT_OFFSET = 10_000
EPSILON_UNIT = 300.9
PAYOFF_FLOOR = 0.0
PAYOFF_SCALE = 114.28571428571429
MOTIVE_SCALE = 232.1555734361921
CVAR_SAMPLES = 1000
TORCH_SEED = 1
RANDOM_ARM_SEED = 0
FIXED_WEIGHTS = (0.6324768113161516, 0.3675231886838483)
FIXED_EPSILON = FIXED_ALPHA = 0.1
INITIAL_GOALS = (0.70, 0.40, 0.30, 0.50, 0.40, 0.60, 0.50, 0.30)
SAFETY_BANDS = (0.0, 0.45, 0.6, 1.0)
RISK = {"landed": 0.1, "timeout": 0.5, "crashed": 1.0}
ARMS = (
    "adaptive", "fixed", "adaptive_weights_fixed_budgets", "fixed_weights_adaptive_budgets",
    "random_certified", "no_certification", "random_candidate", "baseline_policy", "ppo",
)
POLICY_BASELINES = ("random_candidate", "baseline_policy", "ppo")


@dataclass(frozen=True)
class CandidateEvidence:
    skill_id: str
    payoff: float
    delta_r: float
    delta_n: np.ndarray


class Flights:
    """Cache measured flights without exposing any held-out result to the ranker."""

    def __init__(self, env, registry, contract):
        self.env = env
        self.registry = registry
        self.contract = contract
        self.idle = next(candidate.skill_id for candidate in registry.candidates if candidate.loader == "noop")
        self.pilot = next(candidate.skill_id for candidate in registry.candidates if candidate.loader == "ppo_deterministic")
        self.candidates = tuple(sorted(candidate.skill_id for candidate in registry.candidates
                                       if candidate.skill_id != self.idle))
        self.outcomes = {}

    def flight(self, seed, skill_id):
        key = (seed, skill_id)
        if key not in self.outcomes:
            candidate = self.registry.by_skill(skill_id)
            outcome = rollout(self.env, self.registry.policy(candidate, seed), self.contract, seed)
            terminal_rewards = np.asarray(outcome["raw_rewards"], dtype=float)[:, 0]
            terminal_payoff = terminal_rewards @ (self.contract.gamma ** np.arange(len(terminal_rewards)))
            self.outcomes[key] = {
                "initial_observation": outcome["initial_observation"],
                "result": "crashed" if outcome["crashed"] else "landed" if outcome["landing_success"] else "timeout",
                "terminal_payoff": float(terminal_payoff),
                "objectives": outcome["objectives"],
                "steps": outcome["steps"],
            }
        return self.outcomes[key]

    def evidence(self, seed, skill_id):
        baseline = self.flight(seed, self.idle)
        flight = self.flight(seed, skill_id)
        if flight["initial_observation"] != baseline["initial_observation"]:
            raise RuntimeError(f"Candidate and idle reset to different observations for seed {seed}")
        calculator = ImprovementCalculator({"baseline_payoff": baseline["terminal_payoff"],
                                            "baseline_motives": baseline["objectives"]})
        delta_r, delta_n = calculator.compute_improvements(flight["terminal_payoff"], flight["objectives"])
        return CandidateEvidence(skill_id, flight["terminal_payoff"], float(delta_r), delta_n)


def governor_signal(state):
    """Map MetaMo's goals and modulators to Safety/Fuel weights and gate budgets."""
    individuation, transcendence, _, _, _, self_goal, ethical, _ = state.G
    approach, threshold, securing = state.M[[M_APPROACH, M_THRESHOLD, M_SECURING]] - 0.5
    safety = 0.4 * individuation + 0.6 * self_goal + 0.25 * threshold + 0.5 * securing
    fuel = 0.5 * transcendence + 0.5 * ethical + 0.4 * approach
    scaled = np.exp((np.array([safety, fuel]) - max(safety, fuel)) / 0.35)
    epsilon = np.clip(0.1 - 0.4 * securing + 0.2 * approach, 0.0, 0.5)
    alpha = np.clip(0.1 - 0.4 * securing - 0.2 * threshold + 0.2 * approach, 50 / CVAR_SAMPLES, 0.5)
    return scaled / scaled.sum(), float(epsilon), float(alpha)


def feedback(evidence, outcome, weights, abstained, horizon):
    improvement = evidence.delta_r / PAYOFF_SCALE + float(np.dot(weights, evidence.delta_n)) / MOTIVE_SCALE
    return Stimulus(
        novelty=float(np.tanh(np.linalg.norm(evidence.delta_n) / (np.sqrt(2) * MOTIVE_SCALE))),
        conduciveness=float(0.5 * (1 + np.tanh(improvement / 2))),
        risk=min(1.0, RISK[outcome["result"]] + (0.25 if abstained else 0.0)),
        effort=min(1.0, outcome["steps"] / min(horizon, 1000)),
    )


def admission_gate(record, cds_gate, pds_gate):
    """Apply the payoff floor and try CDS before allowing a PDS deficit."""
    if record.payoff < PAYOFF_FLOOR:
        return None
    if cds_gate.admit(record.delta_r, record.delta_n):
        return cds_gate.get_gate_type()
    if pds_gate.admit(record.delta_r, record.delta_n):
        return pds_gate.get_gate_type()
    return None


def certify(records, tolerance, model, geometry, alpha):
    """Apply full-simplex CDS then PDS. Keep MDN and CVaR as diagnostics."""
    if model is None or model.model is None:
        raise ValueError("per-start diagnostics require an approved MDN")
    pds_gate = PDSGate(tolerance)
    cds_gate = CDSGate()
    cvar_gate = CVaRGate(confidence=alpha, n_samples=CVAR_SAMPLES)
    verdicts = {}
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(TORCH_SEED)
        concentration, caps = model.model.forward_inference(torch.tensor(geometry.context, dtype=torch.float32))
        concentration, caps = concentration.numpy(), caps.numpy()
        for record in records:
            meets_floor = record.payoff >= PAYOFF_FLOOR
            gate = admission_gate(record, cds_gate, pds_gate)
            verdicts[record.skill_id] = {
                "own_payoff": record.payoff, "delta_r": record.delta_r, "delta_n": record.delta_n.tolist(),
                "meets_payoff_floor": meets_floor,
                "cds": gate == "CDS",
                "admitted": gate is not None,
                "admission_gate": gate,
                "cvar": meets_floor and cvar_gate.admit(record.delta_r, record.delta_n, concentration),
            }
    return verdicts, {"concentration": concentration.tolist(), "support": caps.tolist(),
                      "covers_weights": bool(np.all(np.asarray(geometry.weights) <= caps + 1e-9))}


def evaluate_arm(arm, seeds, offset, flights, model, evidence_by_seed, *, selector="subrep"):
    if selector != "subrep" and (selector != "magus" or arm not in ("adaptive", "fixed")):
        raise ValueError(f"Unsupported selector and arm: {selector}, {arm}")
    bimonad = MetaMoPseudoBimonad(OpenPsiAppraisal(), MagusDecision())
    state = MotivationalState(np.array(INITIAL_GOALS), np.full(NUM_MODULATORS, 0.5))
    stimulus = Stimulus(0.0, 0.5, 0.5, 0.0)
    steps = []
    for index, seed in enumerate(seeds):
        execution_seed = seed + offset
        verdicts, mdn, selection_score, signal = {}, None, None, None
        abstained = False
        if arm == "ppo":
            chosen = flights.pilot
        elif arm == "baseline_policy":
            chosen = flights.idle
        elif arm == "random_candidate":
            rng = np.random.default_rng(RANDOM_ARM_SEED + index)
            chosen = flights.candidates[int(rng.integers(len(flights.candidates)))]
        else:
            weights, epsilon, alpha = governor_signal(state)
            appraisal_weights = weights
            if arm in ("fixed", "fixed_weights_adaptive_budgets"):
                weights = np.asarray(FIXED_WEIGHTS)
            if arm in ("fixed", "adaptive_weights_fixed_budgets"):
                epsilon, alpha = FIXED_EPSILON, FIXED_ALPHA
            tolerance = epsilon * EPSILON_UNIT
            signal = {"weights": weights.tolist(), "epsilon": epsilon, "alpha": alpha, "tolerance": tolerance}
            geometry = replace(project(state, stimulus, tolerance), weights=tuple(weights))
            records = evidence_by_seed[seed]
            verdicts, mdn = certify(records, tolerance, model, geometry, alpha)
            passers = [record for record in records if verdicts[record.skill_id]["admitted"]]
            eligible = records if arm == "no_certification" else passers
            abstained = not eligible
            if abstained:
                chosen = flights.idle
            elif arm == "random_certified":
                rng = np.random.default_rng(RANDOM_ARM_SEED + index)
                record = eligible[int(rng.integers(len(eligible)))]
                chosen, selection_score = record.skill_id, score_skill_entry(record, weights)
            elif selector == "magus":
                admitted = {record.skill_id for record in eligible}
                actions = [candidate.action for candidate in flights.registry.candidates
                           if candidate.skill_id in admitted]
                context = bimonad.decision_context(state, stimulus)
                action, _ = bimonad.decision.decide(context, actions)
                chosen = flights.registry.resolve(action).skill_id
                selection_score = float(bimonad.decision.score_candidate(context, action))
            else:
                chosen, selection_score = select_best_skill_entry(eligible, weights)

        execution = flights.flight(execution_seed, chosen)
        actual = flights.evidence(execution_seed, chosen)
        next_feedback = None
        if arm not in (*POLICY_BASELINES, "fixed"):
            stimulus = feedback(actual, execution, appraisal_weights, abstained, flights.contract.horizon)
            context = bimonad.decision_context(state, stimulus)
            state = bimonad.transition_selected(context, flights.registry.by_skill(chosen).action)
            next_feedback = asdict(stimulus)
        steps.append({"certification_seed": seed, "execution_seed": execution_seed, "selected": None if abstained else chosen,
                      "flown": chosen, "result": execution["result"], "steps": execution["steps"],
                      "execution_delta_r": actual.delta_r, "execution_delta_n": actual.delta_n.tolist(),
                      "fuel_cost": -execution["objectives"][1], "selection_score": selection_score,
                      "signal": signal, "verdicts": verdicts, "mdn": mdn, "feedback": next_feedback})
    return steps


def summarize(steps):
    outcomes = Counter(step["result"] for step in steps)
    admissions = Counter(verdict["admission_gate"] for step in steps for verdict in step["verdicts"].values()
                         if verdict["admission_gate"] is not None)
    bands = {}
    for lower, upper in zip(SAFETY_BANDS, SAFETY_BANDS[1:]):
        matching = [step for step in steps if step["signal"] is not None
                    and lower <= step["signal"]["weights"][0]
                    and (step["signal"]["weights"][0] < upper or upper == 1.0)]
        bands[f"{lower:g}–{upper:g}"] = {
            "outcomes": dict(Counter(step["result"] for step in matching)),
            "flown": dict(Counter(step["flown"] for step in matching)),
        }
    return {
        "episodes": len(steps), "landings": outcomes["landed"], "crashes": outcomes["crashed"],
        "timeouts": outcomes["timeout"], "fallbacks": sum(step["selected"] is None for step in steps),
        "selections": dict(Counter(step["selected"] for step in steps if step["selected"] is not None)),
        "admissions_by_gate": dict(admissions),
        "mean_fuel_cost": mean(step["fuel_cost"] for step in steps),
        "mean_terminal_payoff_delta": mean(step["execution_delta_r"] for step in steps),
        "by_safety_weight": bands,
    }


def compare_ranker_steps(subrep, magus):
    """Count paired changes in choices, admission, and successful landings."""
    pairs = list(zip(subrep, magus, strict=True))
    if any(a["execution_seed"] != b["execution_seed"] for a, b in pairs):
        raise ValueError("ranker comparisons require the same execution seeds")
    return {
        "different_selections": sum(a["selected"] != b["selected"] for a, b in pairs),
        "different_admission_sets": sum(
            {k for k, v in a["verdicts"].items() if v["admitted"]}
            != {k for k, v in b["verdicts"].items() if v["admitted"]} for a, b in pairs
        ),
        "magus_minus_subrep_landings": sum(int(b["result"] == "landed") - int(a["result"] == "landed")
                                          for a, b in pairs),
    }


def admission_transfer(steps, flights):
    """Recheck prior approvals on the held-out starts after ranking is finished."""
    cds = CDSGate()
    checked = passed = 0
    for step in steps:
        pds = PDSGate(step["signal"]["tolerance"])
        for skill_id, verdict in step["verdicts"].items():
            if verdict["admitted"]:
                measured = flights.evidence(step["execution_seed"], skill_id)
                checked += 1
                passed += int(admission_gate(measured, cds, pds) is not None)
    return {"checked": checked, "still_admitted": passed}


def evaluate(env, registry, contract, model, seeds, output, *, ranker="subrep"):
    """Certify from the decision seed and compare same-seed and unseen execution."""
    if ranker not in ("subrep", "metamo", "both"):
        raise ValueError(f"Unknown ranker: {ranker}")
    run_subrep = ranker in ("subrep", "both")
    run_magus = ranker in ("metamo", "both")
    arms = {arm: (arm, "subrep") for arm in (ARMS if run_subrep else ("ppo",))}
    pairs = {}
    if run_subrep:
        pairs["subrep"] = ("adaptive", "fixed")
    if run_magus:
        pairs["metamo"] = ("magus_adaptive", "magus_fixed")
        arms.update({f"magus_{arm}": (arm, "magus") for arm in ("adaptive", "fixed")})

    flights = Flights(env, registry, contract)
    evidence = {seed: [flights.evidence(seed, skill_id) for skill_id in flights.candidates] for seed in seeds}
    results = {}
    for mode, offset in (("same_seed", 0), ("held_out", HELD_OUT_OFFSET)):
        steps = {name: evaluate_arm(arm, seeds, offset, flights, model, evidence, selector=selector)
                 for name, (arm, selector) in arms.items()}
        summaries = {arm: summarize(episodes) for arm, episodes in steps.items()}
        by_ranker = {}
        for name, (adaptive, fixed) in pairs.items():
            by_ranker[name] = {
                "adaptive_minus_fixed_landings": summaries[adaptive]["landings"] - summaries[fixed]["landings"],
                "adaptive_minus_ppo_landings": summaries[adaptive]["landings"] - summaries["ppo"]["landings"],
                "different_adaptive_fixed_choices": sum(a["selected"] != b["selected"]
                                                       for a, b in zip(steps[adaptive], steps[fixed], strict=True)),
            }
        if run_subrep:
            by_ranker["subrep"].update({
                "different_weights_only_choices": sum(a["selected"] != b["selected"] for a, b in
                                                       zip(steps["adaptive_weights_fixed_budgets"], steps["fixed"], strict=True)),
                "different_budgets_only_choices": sum(a["selected"] != b["selected"] for a, b in
                                                       zip(steps["fixed_weights_adaptive_budgets"], steps["fixed"], strict=True)),
            })
        results[mode] = {"arms": summaries, "paired": by_ranker["subrep" if run_subrep else "metamo"],
                         "paired_by_ranker": by_ranker, "steps": f"{mode}.json"}
        if ranker == "both":
            results[mode]["ranker_comparison"] = {
                arm: compare_ranker_steps(steps[arm], steps[f"magus_{arm}"]) for arm in ("adaptive", "fixed")
            }
        atomic_write_json(output / f"{mode}.json", steps)

    for name, (adaptive, _) in pairs.items():
        key = "adaptive_admission_transfer" if name == "subrep" else "magus_adaptive_admission_transfer"
        results["held_out"][key] = admission_transfer(steps[adaptive], flights)
    return {
        "modes": results, "arms": list(arms), "ranker": ranker,
        "primary_comparison": list(pairs["subrep" if run_subrep else "metamo"]),
        "ranker_arms": {name: {"adaptive": adaptive, "fixed": fixed} for name, (adaptive, fixed) in pairs.items()},
        "settings": {"held_out_execution_offset": HELD_OUT_OFFSET, "epsilon_unit": EPSILON_UNIT,
                     "payoff_floor": PAYOFF_FLOOR, "appraisal_scales": {"payoff": PAYOFF_SCALE, "motive": MOTIVE_SCALE},
                     "risk": RISK, "gates": "cds_then_pds_full_simplex", "cvar_samples": CVAR_SAMPLES,
                     "cvar_role": "diagnostics", "torch_seed": TORCH_SEED, "random_arm_seed": RANDOM_ARM_SEED,
                     "safety_weight_bands": SAFETY_BANDS,
                     "fixed_signal": {"weights": FIXED_WEIGHTS, "epsilon": FIXED_EPSILON, "alpha": FIXED_ALPHA},
                     "baseline_and_fallback": flights.idle, "candidate_pool": flights.candidates,
                     "evaluation_payoff": "discounted terminal reward; landing also contributes to Safety",
                     "state_update": "local MetaMo transition for the flown controller; independent history per arm and mode"},
    }
