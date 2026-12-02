# MetaMo–SubRep Integration

Connects MetaMo's motivational system to SubRep's controller certification and
reuse pipeline in **MO-LunarLander**. SubRep is pinned as a Git submodule under
`external/subrep`.

## How it works

1. Test each controller and the idle baseline using the same seeds, starting
   observations, and measurement settings.
2. Use SubRep's CDS and PDS gates to certify skills based on their measured
   **safety** and **fuel** improvements. Save the certificates with the test evidence.
3. Map MetaMo's motivational state to safety and fuel weights. In contextual mode,
   the trained MDN supplies limits on the range of weights used for screening.
4. Have SubRep screen the skills. Depending on the selection mode, MAGUS or
   SubRep chooses one of the eligible skills.
5. Run the chosen controller for one episode and feed its outcome into the next
   appraisal. With no eligible skill, recovery stops or uses an approved backup
   for a matching evaluated start and seed.

The repository saves rejected attempts. The scheduler can queue retests after a
relevant change and tracks cooldowns, retry budgets, and penalties that decay
over time. If a skill crashes after crash-free certification tests, the review
workflow can queue a supplied replacement for testing on the crash seed.

## Setup

Run these commands from the **repository root**, using Python 3.12 on Linux.

```bash
git submodule update --init --recursive
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install swig
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lander.txt
```

## Run

### Basic lander run

Check that MetaMo and SubRep work together end to end. SubRep certifies skills
across the full range of safety and fuel weights, the repository reloads the saved
library, and MAGUS selects an eligible skill to run in the simulator. Recovery
stops when no skill qualifies. Use `--resume` with the same measurement settings
to reuse the saved library. Results go to `report.json` and `execution.jsonl`
in the output directory.

```bash
python -m integration.lander --output artifacts/lander-run
python -m integration.lander --output artifacts/lander-run --resume
```

### Complete experiment

Train the contextual MDN and validate it on separate seeds. Compare both selection
modes, `subrep_filter_then_magus` and `subrep_selects`, under global and
contextual certification. Separate probes test backup applicability, decision
timeouts, and skill reevaluation.

```bash
python -m integration.lander.complete --output artifacts/complete-run
```

Use a fresh output directory for each complete experiment. Outputs include
`report.json`, `mdn.pt`, `model_validation.json`, raw evidence,
certified repositories, and execution traces. The experiment also runs the
upstream SubRep demo separately by default. Pass `--skip-reproduction` to skip
that demo.

## Tests

```bash
python -m pytest integration/tests -q
python -m pytest integration/tests -q --run-pipeline
```

Pass `--run-pipeline` to include the simulator tests. The validation script runs
the integration tests and selected SubRep tests, saves the results to `tests.xml`,
and runs the complete experiment if the tests pass.

```bash
python integration/scripts/validate_lander.py --output artifacts/validated-lander
```

## Code layout

```text
integration/
├── lander/
│   ├── __main__.py             # Basic pipeline entry point
│   ├── complete.py             # Complete experiment entry point
│   ├── runtime/
│   │   ├── coordinator.py      # Screening, selection, execution and feedback
│   │   ├── deadlines.py        # Decision watchdog
│   │   └── recovery.py         # Backup approval and applicability
│   ├── motivation/
│   │   ├── motives.py          # Objective weights and geometry
│   │   └── contextual.py       # MDN training, validation and inference
│   ├── evaluation/
│   │   ├── evidence.py         # Rollouts and matched baseline comparisons
│   │   └── experiments.py      # Training data and runtime measurements
│   ├── skills/
│   │   └── registry.py         # Controller identities and executable policies
│   ├── repository/
│   │   ├── storage.py          # Admission, certificates and snapshots
│   │   ├── persistence.py      # Durable JSON writes
│   │   ├── scheduler.py        # Bounded reevaluation and retry budgets
│   │   └── reviews.py          # Anomaly and replacement review workflow
│   └── shared/
│       ├── contracts.py        # Measurement contracts and input validation
│       └── vendor.py           # Repository paths and SubRep imports
├── tests/                      # Unit, audit and simulator tests
└── scripts/
    └── validate_lander.py     # Run the tests and the complete experiment
```

Certificates summarize measured performance against the idle baseline on the
tested episodes. Controller identities include source fingerprints, so reuse
saved repositories with the source version that produced them.
