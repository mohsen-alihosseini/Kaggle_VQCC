# Experiment Log

Track every change systematically: **hypothesis → change → exact local metrics → generator commit → keep/drop**.

## Reference Baselines
Fill these in once you run the official reference generators locally:

| Task | `Q` (qubits) | `T` (Toffolis) | Extra | Reference Cost (`cost_ref`) |
|---|---:|---:|---|---:|
| `invsqrt` | — | — | T gates: — | — |
| `dqi` | — | — | `eps_plus`: — | — |
| `dfthcsos` | — | — | `lambda_eff`: — | — |

## `invsqrt` Experiments (`cost = Q * (T + T_gates / 4)`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | T gates | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `inv-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |

## `dqi` Experiments (`cost = R(eps_plus) * Q^2 * T`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `eps_plus` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dqi-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |

## `dfthcsos` Experiments (`cost = lambda_eff * T * Q`)

| ID | Date | Commit | Hypothesis / Change | `Q` | `T` | `lambda_eff` | Cost | vs Ref | Verified? | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `dft-000` | — | — | Official reference baseline | — | — | — | — | 1.00× | — | — |

## Submissions

| Sub ID | Date | `invsqrt` | `dqi` | `dfthcsos` | Local Score | Public LB | Prize-Eligible? |
|---|---|---|---|---|---:|---:|---|
| `sub-000` | — | `inv-000` | `dqi-000` | `dft-000` | — | — | Yes |
