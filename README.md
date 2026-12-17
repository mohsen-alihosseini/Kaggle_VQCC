# Kaggle — Verifiable Quantum Circuit Compilation (VQCC)

Workspace for [Google Quantum AI – Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation).

See [SUMMARY.md](SUMMARY.md) for a concise overview of the approach and results, and [EXPERIMENTS.md](EXPERIMENTS.md) for the full experiment log.

- **Entry & team merger deadline:** Jan 13, 2027 (11:59 PM UTC)
- **Final submission deadline:** Jan 20, 2027 (11:59 PM UTC)
- **Strategy:** Focus deeply on one primary task (starting with `invsqrt`) for maximum learning and a realistic shot at a single-task prize (\$10,000), keeping the other two tasks on official reference generators until ready to optimize or team up.

## Prize Eligibility Checklist (Discussion #768065)
- [ ] Repo is licensed under Apache-2.0 (`LICENSE`).
- [ ] Every submitted `.kmx` / `.kmb` file is **programmatically generated** from source code in this repo (no external pre-compiled `.kmx`/`.kmb` inputs or unexplained raw gate dumps).
- [ ] Any saved parameters (e.g., `submission.npz`, angles) include the search/optimization code that produced them, and the generator deterministically emits the exact submitted circuits.
- [ ] All three tasks satisfy the rule (official reference generators are fine for the other two tasks).
- [ ] Any reused permissive open-source generators preserve their `LICENSE` / `NOTICE` attribution.
- [ ] Methodology and rebuild instructions are documented clearly for human review.

## Setup

```bash
source .venv/bin/activate
```

### Download Competition Data
1. Accept the competition rules on Kaggle (and add your API token to `~/.kaggle/kaggle.json` with `chmod 600 ~/.kaggle/kaggle.json`).
2. Download and unzip:

```bash
mkdir -p data
kaggle competitions download -c google-verifiable-quantum-circuit-compilation -p data
unzip -o data/google-verifiable-quantum-circuit-compilation.zip -d data/
```

## Project Layout

```text
├── LICENSE                  # Apache-2.0 license (required for cash prizes)
├── README.md                # Setup, workflow, and compliance checklist
├── EXPERIMENTS.md           # Structured experiment log (one change at a time)
├── data/                    # Official Kaggle dataset & reference scripts (gitignored)
├── build/                   # Generated .kmx/.kmb/.npz outputs (gitignored)
├── submissions/             # Packaged .zip submissions (gitignored)
├── src/
│   ├── scoring.py           # Exact local cost & geometric-mean score formulas
│   ├── pack_submission.py   # Validates and zips a submission directory
│   ├── invsqrt/             # Benchmark I (Fusion): fixed-point 1/sqrt(x) phasing
│   ├── dqi/                 # Benchmark II (Optimization): Reed–Solomon decoder
│   └── dfthcsos/            # Benchmark III (Chemistry): tensor factorization & angles
├── scripts/                 # End-to-end build / verify / submit helpers
├── notebooks/               # Exploratory or public educational notebooks
└── tests/                   # Unit & determinism tests
```

## Useful Commands

```bash
# Run unit tests
pytest

# Validate and package a build directory into a submission zip
python src/pack_submission.py --build-dir build --out submissions/sub_001.zip
```
