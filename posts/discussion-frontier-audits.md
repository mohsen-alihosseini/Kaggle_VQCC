# Exact audits of the 33.64 frontier: what is provably left in invsqrt, DQI and dfthcsos

I spent a few days trying to push past the public 33.64 frontier with exact analysis instead of more search. Most of it
came back null. These nulls are exact, though, not sampled, so I'm posting them to save everyone some compute.
The parsing, pricing and diff tools are in this notebook: **[VQCC circuit toolkit: inspect, price, diff](https://www.kaggle.com/code/mohsenavr/vqcc-circuit-toolkit-inspect-price-diff)**.

All numbers are for the public frontier files (the 33.64372 submission), verified with the official verifiers.

## invsqrt (V26 lineage, Q = 36, mean 1,431.8 Toffolis/shot, 33 non-Clifford rotations)

- **0 removable Toffolis.** I built the exact algebraic normal form of every gate's controls over all 3.13M inputs
  × every measure-reset outcome. Restricting the audit to x ≤ 65,536 would have "found" 41.8 removable Toffolis per
  shot: one CCZ fires in only 2 of 65,536 shots. **Sampled gate audits are unsound on this task.**
- 48 conditioned gates never execute. They already cost nothing, since conditioned gates count only when they run.
- **No route to Q = 35:** an exact GF(2) liveness rank shows 5,972 steps that need all 36 qubits at once, so no
  CX-only rewiring frees a qubit.
- **The 33 rotation angles are already LP-optimal** for the verifier's worst-case margin. Re-tuning them gains a
  factor of 1.0000006 in margin.
- **No rotation can be dropped.** Removing any one of the 33 (each costs about 7.15 Toffoli-equivalents) is infeasible
  even after re-optimising the other 32. The smallest leaves a margin of −3.9e7 units.

## DQI (Q = 900, 132M operations)

- **No qubit to save by relabelling.** Liveness computed straight from the `.kmb` columns shows all 60 workspace
  qubits live together for 29.5M of the 132M ops (824 separate runs). Going below 900 qubits needs a decoder
  redesign, not a cleanup pass.

## dfthcsos (15 loaders, 3,220 CCX per pass)

- **0 removable CCX** in the loaders I checked gate by gate (k = 0, 7, 14), exactly, in both directions on all
  1,219 addresses.
- **Nothing to recompute away:** 0 of the 3,220 ANDs lies in the GF(2) span of earlier signals.
- **The loaders come in two architectures, both near their bound.**
  - The `lb=3` loaders (k = 0, 1, 5, 7, 11) are a 143-AND cache plus 94–97 products. A GF(2) pair-cover counting
    bound gives at least 94 products for a generic 151 × 7 × 30 tensor, so at most one AND per loader is left;
    k = 11 is already at 94.
  - The `lb=4` loaders (the other ten) use a two-level form. It is cheap only because the table was rounded so that
    bit 0 of every slot's delta is separable. Converting an `lb=3` batch to it would mean re-rounding about 2,400
    two-body words, with the error already at the 20 mHa limit.

## Two traps when comparing variants

- **DQI:** the test inputs are seeded from the circuit's hash plus a secret salt, so any change to the DQI circuit
  gets a completely fresh draw. One failure in a draw costs about 0.05 on the leaderboard, the same as about 1,450 extra
  mean Toffolis per shot. A gain or loss of that size from a cosmetic change is the draw, not the circuit.
- **invsqrt:** the mean Toffoli count is a sampled average too, so the cost (about 60,076) moves by about ±0.03 with
  any byte change.

## Credits

The circuits audited here are the community's work. They build on Syed Asad Ali's generators and DQI decoder lineage
(Apache-2.0), Atakan Aldemir's invsqrt V26 and DQI region rebuilds, the Gauge-Prox / two-window DQI lineage
(ViberTeam, youichwada and others) and Kozykorpesh's chemistry refit. I only wrote the audit tools.

If this saved you some compute, an upvote helps others find it. Questions and corrections are welcome below.
