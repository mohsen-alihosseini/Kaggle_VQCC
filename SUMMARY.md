# Project Summary — Verifiable Quantum Circuit Compilation (VQCC)

This repository documents an Apache-2.0, fully reproducible solution workflow for the [Google Quantum AI – Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) Kaggle competition.

## Problem & Metric
The competition evaluates compressed, fault-tolerant quantum subroutines across three benchmarks (`invsqrt`, `dqi`, `dfthcsos`), scored by the geometric mean of baseline-to-submission cost improvement:

$$\text{Score} = \left(\prod_{b=1}^{3} \frac{\text{cost}_b^{\text{ref}}}{\text{cost}_b}\right)^{1/3}$$

All initial scratch work focused on **Benchmark I (`invsqrt` — Fusion Energy)** (`sub-001`–`sub-004`), before establishing a full three-task **clean from-source Apache-2.0 baseline** (`sub-005`) rebuilt from [syed3000/vqcc-own-circuit-portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) v17 (original builder: **Syed Asad Ali**; see [NOTICE](NOTICE) and [LICENSE](LICENSE)):
- **Task:** For every integer $x \in [1, 3\,133\,452]$ (22 qubits), apply the phase $\exp(2\pi i / \sqrt{x})$ with relative error strictly below $2^{-24}$, restore `x`, and return all scratch qubits to $|0\rangle$.
- **Cost (lower is better):** $Q \times (\text{Toffolis} + T / 4)$, where $Q$ is peak qubit count and $T$ includes `Z_POW` rotation synthesis cost (`0.56 log₂(1/ε) + 5.3` T gates each).
- **Reproducibility (Discussion #768065):** Every submitted `.kmb` / `.kmx` circuit is deterministically generated from Apache-2.0 Python source code, accompanied by the exact search scripts that discovered any tuned parameters.

## Verified Progress (`invsqrt`)

| Run | Method | `Q` | Toffolis | `Teq` | Cost (`Q × C`) | vs. Ref | Verification |
|---|---|---:|---:|---:|---:|---:|---|
| `inv-000` | Official Newton–Raphson reference | 260 | 7,735 | 7,971.6 | ~2,076,650 | 1.00× | Matches sample SHA-256 |
| `inv-001` | Chebyshev cubics + tight widths + early `c3` free + pebbling | 164 | 9,653 | 9,906.4 | 1,624,656 | 1.28× | Full 3.13M `PASS` · LB **`1.08528`** |
| `inv-002` | + Horner offsets + `bias_sq=1` + signed `bias_z=-14` + `(11,16,27,28,28)` | 166 | 8,833 | 9,098.1 | 1,510,285 | 1.37× | Full 3.13M `PASS` · LB **`1.11201`** |
| `inv-003` | From-scratch QROM piecewise-quadratic Horner + 4-bit barrel shifter + Cuccaro adder | 104 | 4,442 | 4,692.7 | 488,040 | 4.25× | Full 3.13M `PASS` · LB **`1.62048`** |
| **`inv-004`** | **Dyadic `[1,2)` QROM Horner (`fb=7`) + growing-width mul + Cuccaro `r1-=tmp` + per-interval `c0`** | **84** | **3,338** | **3,794.7** | **318,754** | **6.51×** | **Full 3.13M `PASS` · LB `1.86771`** |
| **`inv-v17`** | **From-source rebuild of `syed3000/vqcc-own-circuit-portfolio` v17 (Apache-2.0, Syed Asad Ali)** | **43** | **1,436.1** | **1,684.6** | **72,439.3** | **28.67×** | **65k `PASS` · exact SHA `70fe5f79…7692` · LB `28.71611` (#2,804)** |

### Key Ideas Behind the Gains
1. **Scale-invariant fixed-point search (`src/invsqrt/search.py`):** After normalizing $x$ by leading zero pairs, relative error depends only on the `2,350,089` unique normalized values `x_norm`, letting us screen thousands of bit-width configs in seconds.
2. **Chebyshev-node cubics & register lifetime optimization (`src/invsqrt/generator.py`):**
   - Replaced the baseline's coefficients with 4-interval Chebyshev-node cubics.
   - Immediately uncomputed and freed `c3` right after Horner step 1 using pure-Clifford gates (`0` extra Toffolis).
   - Allocated registers lazily so `y1`'s denormalization extension reuses `scratch` qubits (`0` overlap).
   - Applied Bennett pebbling to Horner intermediates (`c1`, `c2`) and `square`, trading modest extra Toffolis for a **−37% drop in peak qubits** (`260 → 164`).
3. **Zero-Toffoli rounding bias & Newton–Raphson centering (`src/invsqrt/search_bias.py`):**
   - Folded downward-truncation offsets into the Horner polynomial coefficients and initialized `square` with `bias_sq = 1` via free Clifford `X` gates.
   - Because Newton–Raphson's error (`−1.5 · err_y0²`) is strictly negative, folded a **signed** `bias_z = -14` directly into `_correct`'s two's-complement constant `(3 << wz) + 1 - bias_z` (**0 extra gates, 0 extra qubits**). This acts as a multiplicative relative-error shift, shrinking `wc` from `17 → 16` and `d` from `14 → 11` and cutting Toffolis by `−820` vs. `inv-001`.
4. **From-scratch QROM piecewise-quadratic Horner (`src/invsqrt/qrom_horner.py`):** Replaced Newton–Raphson entirely with 192 Chebyshev-quadratic intervals on `[1, 4)` (`fb = 6`), a 4-qubit binary barrel shifter (replacing 10 unary flags), skip-zero `unary_iteration` QROM loads, and a Cuccaro low-ancilla ripple-carry adder — dropping to `Q = 104`, `T = 4,442`, **`488,040` (`4.25×` vs. reference)**.
5. **Dyadic `[1, 2)` QROM Horner + growing-width multiply (`src/invsqrt/dyadic_horner.py`):** Normalized `x` to `M ∈ [1, 2)` with a 5-qubit binary barrel shifter (`e = 2s + parity`, folding `1/√2` into the `parity=0` table for 256 zero-waste entries at `fb = 7`), separated `c0` phasing from `p1`, accumulated `p1` and `tmp = d·c2` in reverse order (`m = dm..1`) so every `iadd` stays narrow, used Cuccaro on `r1 -= tmp` (`1` carry ancilla instead of `19`), enabled measurement-based `del_lookup`, and centered each interval's `c0` offset exactly — hitting `Q = 84`, `T = 3,338`, **`318,754` (`6.51×` vs. reference)**.
6. **Zero-upload Kaggle pipeline (`scripts/make_kaggle_notebook.py`):** Builds a self-contained Jupyter notebook that loads Kaggle's official `kickmix.so`, regenerates `invsqrt.kmb` with identical SHA-256 across Python 3.12 (local) and Python 3.13 (Kaggle), verifies it, and bundles `submission.zip` directly with `/kaggle/input/.../sample_submission/` (`dqi.kmb` + `dfthcsos/`).

7. **Full 3-task clean from-source Kaggle baseline (`scripts/make_v17_notebook.py`):** Rebuilds `dfthcsos` (`15` `angle_k_*.kmb` loaders, `11s`), `dqi` (`D70 Lane B v2`, `Q=890`, `828.8 MB`, `486s`, SHA `fc2564c6…83c5`), and `invsqrt` (`Q=43`, `302.4 KB`, `803.5s`, exact upstream SHA `70fe5f79…7692`) directly from the unpacked Apache-2.0 generators in `syed3000/vqcc-own-circuit-portfolio` v17 — working around Kaggle's dataset auto-extraction by re-packing `vendor/d70-source.zip`, `syed_source.zip`, and 7 auto-extracted `.json.gz` files while copying zero prebuilt `.kmb` binaries. Preserves `UPSTREAM_LICENSE` and `UPSTREAM_NOTICE` and submitted as **`sub-005`** (`vqcc-from-source-v17` v5, `scriptVersionId=384546872`) → **LB `28.71611` (`#2,804`)**.

## Quick Reproduce

```bash
# 1. Activate environment (after installing dependencies from pyproject.toml)
source .venv/bin/activate

# 2. Build & verify inv-002 deterministically
python -m src.invsqrt.generator --config src/invsqrt/best_inv002.json --out build/invsqrt_002.kmb
python scripts/fast_verify_invsqrt.py build/invsqrt_002.kmb

# 3. Generate self-contained Kaggle submission notebook
python scripts/make_kaggle_notebook.py --config src/invsqrt/best_inv002.json --out notebooks/vqcc_inv002_submit.ipynb
```

For detailed metrics, SHA-256 hashes, and submission tracking, see [EXPERIMENTS.md](EXPERIMENTS.md). For setup and Discussion #768065 compliance checks, see [README.md](README.md).

## Roadmap
- **Completed (2026-12-19):** `sub-006` = public frontier portfolio (inverse V26 `Q=36` 34.57×, DQI V6 80.13×, chemistry refit 13.75×), re-verified on Kaggle (`mohsenavr/vqcc-frontier-verify`) → **LB `33.64372`**. Exact symbolic audits (`scripts/kmx_anf.py`, `scripts/gate_audit.py`, `scripts/liveness_invsqrt.py`) prove the frontier inverse has no removable Toffoli and needs 36 linearly independent qubits at 5,972 steps, and the chemistry loaders have no removable CCX — further gains need new arithmetic (inverse), a better loader synthesizer (chemistry) or decoder work (DQI). Heavy runs go through `scripts/kaggle_run.py`.
- **Completed (2026-12-19, later):** `sub-007` = **prize-eligible rebuild** of all 18 files from `mliston/vqcc-milestone-generators-32-30740` (`scripts/rebuild_liston_kit.sh`; 18/18 byte-identical, official PASS, local 32.179, **public LB 32.30740**). Host ruling (Discussion 768065): cash prizes need generator code for every `.kmb`; reused public binaries (`sub-006`) count for LB/medals only. Null results: invsqrt rotation angles are already LP-optimal and no rotation can be dropped (`scripts/invsqrt_angle_lp.py`); DQI frontier keeps all 60 workspace qubits live for 29.5M ops (`scripts/kmb_liveness.py`); DQI frontier fails ~1e-5 of shots across 6 salts (expect ≈ -0.05 on the private redraw). Medal lines on 2026-12-19: bronze 33.64356 (#518), silver 33.65017 (#259); we are #357.
- **Completed (2026-12-19, DQI failure investigation):** the frontier DQI fails ≈0.73 times per 102,400-shot draw (32 exact re-draws of the verifier's shot stream: 17 value + 6 phase failures), so its 0-error public draw is worth ≈ −0.034 on a fresh draw. Phase failures come in three classes traced to Gauge-Prox V32's regions (`scripts/dqi_region_attr.py`); reverting V32's regions 4–17 to `de246c6a`'s exact versions (`5dc1aff9`, +21.5 mean T) removes all of them and the k = 22 class (0 phase vs 3 in 14 matched draws, identical value failures). The bulk value class (λ ≈ 0.53) is a deterministic mis-decode older than Dec 9; designs without it cost +5–13% T. Rules allow 2 final selections: `sub-006` + the revert candidate hedge the shared frontier draw.
- **Completed:** Confirmed `sub-005` Public LB at **`28.71611` (`#2,851`)** (`vqcc-from-source-v17` v5). Built original from-source `dfthcsos` GPU trainers (`v1`–`v14`, proved the `~2,800 mHa²` `brot=7` quantization wall across 3 shapes after `v13` reached `18.26 / 18.32 mHa` continuous). Profiled `invsqrt` `Q=43` (`vqcc-invsqrt-opt-v1` v1–v4): stripped `588` dead ops, verified full `3.13M` (`72,440.2`), mapped `274 CCX + 29 CCZ` inside `PUSH_CONDITION` blocks, and confirmed `Z_POW` pruning hits exact `2^-24` tolerance across all `3.13M` inputs.
- **Improve 1 high-leverage task on top of v17:**
  - `dfthcsos` (`11.38× → 13.75×`, +20.9% room; fast ~10s local NumPy/SciPy iteration on `submission.npz` weights / angle-table rank).
  - `dqi` (`72.6× → 80.13×`, +10.4% room; verify 0-fail-shot robustness across multiple unseen salts).
  - `invsqrt` (`28.67× → 34.57×`, +20.6% room; squeezing `Q=43 → 36`).
- **Full verification & compliance:** Keep `LICENSE` and `NOTICE` (crediting Syed Asad Ali first) in every derivative artifact, verify all final circuits are generated cleanly from source, and finalize before **Jan 13, 2027** (entry/merger) / **Jan 20, 2027** (final submission).
