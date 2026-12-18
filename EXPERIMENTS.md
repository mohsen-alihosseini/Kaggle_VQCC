# Experiment Log

Track every change systematically: **hypothesis → change → exact local metrics → generator commit → keep/drop**.

## Reference Baselines
Fill these in once you run the official reference generators locally:

| Task | `Q` (qubits) | `T` (Toffolis) | Extra | Reference Cost (`cost_ref`) |
|---|---:|---:|---|---:|
| `invsqrt` | 260 | 7,735 | T gates: 1, rots: 37, T-eq: 7,971.63 | ~2,076,650 *(calibrated from LB)* |
| `dqi` | — | — | `eps_plus`: — | — |
| `dfthcsos` | — | — | `lambda_eff`: — | — |

## `invsqrt` Experiments (`cost = Q * (T + T_gates / 4)`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | T gates | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `inv-000` | 2026-12-17 | `73ea124` | Official reference baseline (`nr_reference_circuit.py`) | 260 | 7,735 | 1 (+37 rots) | 2,072,623 | 1.00× | 65k PASS | SHA-256 matches `sample_submission/invsqrt.kmb`; max rel err `2^-25.07` |
| `inv-001` | 2026-12-17 | `b0c7aea` | Cheb cubics + `(14,17,27,27,27)` + free `c3` + lazy alloc + pebble `horner` & `square` | 164 | 9,653 | 1 (+35 rots) | 1,624,656 | 1.28× | Full 3.13M PASS | 35.2s; deterministic; worst err `95.2%` tol at `x=908713` |
| `inv-002` | 2026-12-18 | `a79cbca` | Cheb + Horner offsets + `bias_sq=1` + signed `bias_z=-14` in `_correct` + `(11,16,27,28,28)` | 166 | 8,833 | 1 (+36 rots) | 1,510,285 | 1.37× | Full 3.13M PASS | 34.9s; SHA `1258c7d2…f3d8`; worst err `97.8%` tol at `x=1138682` |
| `inv-003` | 2026-12-18 | `3ab2e3a` | From-scratch QROM piecewise-quadratic Horner (`fb=6`, `w=(28,22,14)`, `d2=12`, 4-bit barrel shifter, Cuccaro adder, skip-zero unary lookup) | 104 | 4,442 | 1 (+35 rots) | 488,040 | 4.25× | Full 3.13M PASS | 19.6s; SHA `da2eccbe…ea2b`; worst err `94.4%` tol at `x=1077063` |
| `inv-004` | 2026-12-18 | `4c41810` | Dyadic `[1,2)` QROM Horner (`fb=7`, 256 entries, `w0=27,wp=28,w1=20,w2=11,d2=10`, 5-bit barrel shifter, separate `c0`, growing-width mul, Cuccaro `r1-=tmp`, `del_lookup`, per-interval `c0` centering) | 84 | 3,338 | 1 (+64 rots) | 318,754 | 6.51× | Full 3.13M PASS | 21.6s; SHA `25b2a838…8e5b`; worst err `82.9%` tol at `x=2342910` |
| `inv-v17` | 2026-12-18 | `HEAD` | From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 `invsqrt_generator` (Apache-2.0, Syed Asad Ali; 30-stage DAG, re-packed `syed_source.zip` + 7 re-gzipped `.json.gz`) | 43 | 1,436.1 | 1.75 (+34 rots) | 72,439.3 | 28.67× | 65k smoke PASS | `803.5s` on Kaggle; `302,417 B`; SHA `70fe5f79…7692` (`match_upstream=True`) |

## `dqi` Experiments (`cost = R(eps_plus) * Q^2 * T`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `eps_plus` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dqi-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |
| `dqi-v17` | 2026-12-18 | `HEAD` | From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 `dqi_generator` default `D70 Lane B v2` (`paired-plain`, re-packed `vendor/d70-source.zip`) | 890 | 356,677.5 *(359,293 static)* | — | ~3.366e11 | ~72.62× | Rebuilt cleanly | `486.0s` on Kaggle; `828,831,824 B`; SHA `fc2564c6…83c5` (slightly stronger than `stack100`) |

## `dfthcsos` Experiments (`cost = lambda_eff * T * Q`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `lambda_eff` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dft-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |
| `dft-v17` | 2026-12-18 | `HEAD` | From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 `dfthcsos_generator` (`rebuild.py --submission submission.npz`, 15 `angle_k_0..14.kmb`) | — | 4,028/pass | — | ~295.0M | ~11.38× | Rebuilt cleanly | `11.0s` on Kaggle; 15 loaders (`Q=127–128`) + `submission.npz` |

## Submissions

| Sub ID | Date | `invsqrt` | `dqi` | `dfthcsos` | Local Score | Public LB | Prize-Eligible? |
|---|---|---|---|---|---:|---:|---|
| `sub-000` | — | `inv-000` | `dqi-000` | `dft-000` | — | — | Yes |
| `sub-001` | 2026-12-18 | `inv-001` | `dqi-000` | `dft-000` | ~1.085× est. | **1.08528** (#4,726/5,109) | Yes (v3, SHA `4b2b84d0…7236`) |
| `sub-002` | 2026-12-18 | `inv-002` | `dqi-000` | `dft-000` | ~1.112× est. | **1.11201** | Yes (v4, SHA `1258c7d2…f3d8`) |
| `sub-003` | 2026-12-18 | `inv-003` | `dqi-000` | `dft-000` | ~1.620× est. | **1.62048** | Yes (v5, SHA `da2eccbe…ea2b`) |
| `sub-004` | 2026-12-18 | `inv-004` | `dqi-000` | `dft-000` | ~1.868× est. | **1.86771** (#4,590/5,137) | Yes (v6, SHA `25b2a838…8e5b`) |
| `sub-005` | 2026-12-18 | `inv-v17` | `dqi-v17` | `dft-v17` | ~28.71× est. | *Pending* | Yes (from-source `vqcc-from-source-v17` v5 `384546872`; Apache-2.0, `NOTICE` preserved, credits Syed Asad Ali) |
