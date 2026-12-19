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
| `inv-opt-v4` | 2026-12-19 | `HEAD` | Self-inverse dedup (`-588` dead ops: `580 CX + 2 X + 6 Z`) + `Z_POW` pruning probe (`vqcc-invsqrt-opt-v1` v1–v4) | 43 | 1,436.1 | 1.75 (+34 rots) | 72,440.2 | 28.67× | **Full 3.13M PASS** (`90.6s`) | Dropping `q41`/`q40`/`q39` passed 65k (`71,473.9`) but failed full 3.13M by `1e-12` turns (`x=191193`, `207813`, `216459`); confirmed `274 CCX + 29 CCZ` live inside `PUSH_CONDITION` blocks (`2` blocks of `11 CCX`, `5` of `4`, `27` of `3`) — next: architectural Deferred Phase-Repair / `Q=43→36` |
| `inv-frontier` | 2026-12-19 | `HEAD` | Public frontier inverse (Atakan Aldemir V26 lineage on Syed Asad Ali's generator; via `kozykappa/vqcc-33-6437204459-lb-third-eigenvector-swap` output) | 36 | 1,431.8 | 4.50 (+33 rots) | 60,076.0 | 34.57× | **Full 3.13M PASS** (local + Kaggle) | SHA `f926b359…5452`; worst err `0.9988` tol at `x=484`; `rotation_eps 3.03e-13` |
| `inv-audit` | 2026-12-19 | `HEAD` | Exact symbolic gate audit (`scripts/kmx_anf.py`, `scripts/gate_audit.py`: ANF over HMR outcomes × all 3.13M x) + exact GF(2) liveness rank (`scripts/liveness_invsqrt.py`) on `inv-frontier` | 36 | 1,431.8 | — | 60,076.0 | 34.57× | Official 64 shots/x PASS (`200.5M` shots) | **0 removable Toffolis** on the full domain (41.8/shot on `x≤65536` only); 48 never-executing conditioned gates; **5,972 steps need all 36 qubits** (no CX-only path to Q=35); sampled-outcome audits are unsound (missed a CCZ firing in 2/65,536 shots) |

## `dqi` Experiments (`cost = R(eps_plus) * Q^2 * T`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `eps_plus` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dqi-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |
| `dqi-v17` | 2026-12-18 | `HEAD` | From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 `dqi_generator` default `D70 Lane B v2` (`paired-plain`, re-packed `vendor/d70-source.zip`) | 890 | 356,677.5 *(359,293 static)* | — | ~3.366e11 | ~72.62× | Rebuilt cleanly | `486.0s` on Kaggle; `828,831,824 B`; SHA `fc2564c6…83c5` (slightly stronger than `stack100`) |
| `dqi-frontier` | 2026-12-19 | `HEAD` | Public frontier DQI (Youich Wada V6 two-window decoder lineage) | 900 | 316,059.2 | `8.66e-4` (0 errors / 102,400) | 3.0497e11 | ~80.13× | Kaggle official PASS | SHA `52c16613…c340`; `R=1.19126` is the floor for 0 errors at 102,400 shots |

## `dfthcsos` Experiments (`cost = lambda_eff * T * Q`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `lambda_eff` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dft-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |
| `dft-v17` | 2026-12-18 | `53c0a46` | From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 `dfthcsos_generator` (`(8,143,44)`, `brot=8`, `J=5`, 15 `angle_k_0..14.kmb`) | 427 | 14,718 *(4,028/pass + 6,662 heur)* | 46.941 | 295.01M | 11.38× | Rebuilt cleanly | `11.0s` on Kaggle; `e1=e2=19.999988 mHa`, `Lambda=283.38`, `E_gap=3.914898`; `sub-005` |
| `dft-001` | 2026-12-18 | `HEAD` | Original from-source GPU trainer (`v1`–`v9`, `(28,63,17)` `B=63`): FP32+FP64 Adam, `W`-solve, front-loaded `grad_desc` Iterative Snap-and-Heal | 389 *(b=7)* | ~5,001 heur + loaders | 52.82 *(b=7)* | *In progress* | — | `e1=15.79` PASS, `e2=54.66 mHa` | `e2` dropped `361.8→247.7→195.8→58.58→54.66 mHa`; `CONT` hit `20.51 mHa` FP64 (`v9`, `1,558s` on T4 x2) |
| `dft-001-v10` | 2026-12-18 | `HEAD` | Pure `float64` (`v10`, `run/384676324`): `10k` FP64 cont + 15-round front-loaded `grad_desc` Snap-and-Heal (`19,800` total heal steps) | 389 *(b=7)* | ~5,001 heur + loaders | 52.84 *(b=7)* | *In progress* | — | `e1=17.44` PASS, `e2=75.42 mHa` | `2,213.8s` on T4 x2; `CONT FP64 10k` plateaued at `20.809 mHa` (`-0.32 mHa`); `e2` worse than `v9` (`75.42` vs `54.66 mHa`) because fewer heal steps in late rounds (`1000/700/400/0`) — proves FP32 precision is not the bottleneck; bottleneck is continuous headroom (`~20.5 mHa` vs `20 mHa` gate) + healing budget |
| `dft-002-v11` | 2026-12-18 | `HEAD` | Dual-T4 8-shape sweep (`v11`, `run/384701966`): `lam_h2_w=0`, greedy eigpool init, `45k` FP32 Adam + `+100k` deep polish on top 2 (`(9,127,56)` & `(24,63,24)`) | 407 / 390 *(b=7)* | 7,304 / 5,462 heur | 80.09 / 60.62 *(unreg.)* | *In progress* | — | `e2=20.76 / 20.85 mHa` *(cont.)* | `3,184.2s` on T4 x2 (`11.61 MB`, 10 `.npz` saved); `(9,127,45)` dropped `38.7→32.14 mHa` at `45k`; `(8,143,44)` cal. `34.97 mHa` vs `v17` `14.39 mHa`; FP32 `L-BFGS` exited in `0.2s` due to `strong_wolfe` ULP noise |
| `dft-002-v12` | 2026-12-18 | `HEAD` | Dual-T4 FP64 `scipy` `L-BFGS-B` (`v12`, `run/384723551`, `maxcor=60`, `25 min` on top 2 + `5 min` cal.) | 407 / 390 *(b=7)* | 7,304 / 5,462 heur | 80.07 / 60.79 *(unreg.)* | *In progress* | — | `e2=20.56 / 20.62 mHa` *(cont.)* | `1,869.5s` on T4 x2 (`4.66 MB`); `690 ms/eval` (`2,179` evals = `-0.20 / -0.23 mHa`) — **72× slower/step & 25× slower drop/min than FP32 Adam (`9.5 ms/step`)**; confirmed `K_TRUNC=800` matches exact `e2` to `0.005 mHa` |
| `dft-002-v13` | 2026-12-18 | `HEAD` | Dual-T4 2-cycle FP32 Adam (`v13`, `run/384739626`, `2×150k` steps, dropped `+NORM_T_SQ` & `clamp_min`) | 407 / 390 *(b=7)* | 7,304 / 5,462 heur | 80.69 / 60.56 *(unreg.)* | *In progress* | — | `e2=18.26 / 18.32 mHa` *(cont.)* | `3,351.6s` on T4 x2 (`2.45 MB`); **both shapes broke below `20 mHa` continuous** (`20.56→18.26`, `20.62→18.32 mHa`, `-2.3 mHa`) and were still dropping at step `300k` |
| `dft-002-v14` | 2026-12-18 | `HEAD` | Dual-T4 17-round front-loaded `grad_desc` 7-bit Snap-and-Heal (`v14`, `run/384762175`, `~41.2k` heal steps, clean loss, pure `w`-refit, `u1` Snap-and-Heal) | 407 / 390 *(b=7)* | 7,304 / 5,462 heur | 81.28 / 60.18 | FAIL (`e2>20`) | — | **`e1=14.19 / 13.36` PASS**, `e2=56.64 / 56.83 mHa` | `1,556.9s` on T4 x2 (`3.35 MB`); **all 3 shapes (`v9` `54.66`, `v14` `56.64`, `56.83 mHa`) converged to ~`55–57 mHa` at `brot=7`** (`+2,874 mHa²` noise vs `400 mHa²` budget; `PURE w-REFIT` moved `0.0 mHa`); proves generic continuous→`brot=7` Snap-and-Heal hits an architectural wall without `brot=8` (`4×` smaller `Δ²`) or much deeper 7-bit-native optimization |
| `dft-frontier` | 2026-12-19 | `HEAD` | Public frontier chemistry (Kozykorpesh third-eigenvector-swap refit, `(9,127,45)`, `brot=7`) | 405 | 12,862 *(6,440 loaders + 6,422 heur)* | 46.86214 | 244.11M | ~13.75× | Kaggle official PASS (seeds default + 777) | Exact loader audit (`gate_audit.py loader`, both directions × 1,219 addresses): **0 removable CCX** in loaders 0/7/14 — loaders are products of affine address forms; gains need a better multiplicative-complexity synthesizer |

## Submissions

| Sub ID | Date | `invsqrt` | `dqi` | `dfthcsos` | Local Score | Public LB | Prize-Eligible? |
|---|---|---|---|---|---:|---:|---|
| `sub-000` | — | `inv-000` | `dqi-000` | `dft-000` | — | — | Yes |
| `sub-001` | 2026-12-18 | `inv-001` | `dqi-000` | `dft-000` | ~1.085× est. | **1.08528** (#4,726/5,109) | Yes (v3, SHA `4b2b84d0…7236`) |
| `sub-002` | 2026-12-18 | `inv-002` | `dqi-000` | `dft-000` | ~1.112× est. | **1.11201** | Yes (v4, SHA `1258c7d2…f3d8`) |
| `sub-003` | 2026-12-18 | `inv-003` | `dqi-000` | `dft-000` | ~1.620× est. | **1.62048** | Yes (v5, SHA `da2eccbe…ea2b`) |
| `sub-004` | 2026-12-18 | `inv-004` | `dqi-000` | `dft-000` | ~1.868× est. | **1.86771** (#4,590/5,137) | Yes (v6, SHA `25b2a838…8e5b`) |
| `sub-005` | 2026-12-18 | `inv-v17` | `dqi-v17` | `dft-v17` | ~28.71× est. | **28.71611** (#2,804) | Yes (from-source `vqcc-from-source-v17` v5 `384546872`; Apache-2.0, `NOTICE` preserved, credits Syed Asad Ali) |
| `sub-006` | 2026-12-19 | `inv-frontier` | `dqi-frontier` | `dft-frontier` | 33.6437 | **33.64372** (~#310–500 of 5,189; tied ×192) | Apache-2.0 lineage, but binaries are from public notebook output, not rebuilt from source (`mohsenavr/vqcc-frontier-verify` v1 re-verifies all 18 pinned files on Kaggle) |
