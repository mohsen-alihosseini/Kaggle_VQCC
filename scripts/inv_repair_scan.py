"""Where can a measurement repair become free? (invsqrt, own analysis)

An `HMR q b` erases the value v that q holds; when b = 1 the circuit must apply the phase
(-1)^v. That repair costs no Toffolis when v is a quadratic GF(2) polynomial of the other live
qubits at the moment it is applied (Z for the linear terms, CZ for the products). It can be applied
(a) earlier, by moving the HMR up to any step after q's last touch, or (b) later, at any step after
the HMR, as a function of the qubits then live. This scan takes every HMR whose repair costs
Toffolis today (`hmr_cost.json`: Toffolis executed when only that outcome is 1) and, for each step τ
in its window, tests whether v lies in the span of {1, y_i, y_i y_j} of the other qubits at τ.

Values are simulated on N sampled x with every HMR outcome 0 (the branch every shot takes when no
repair fires); a hit is then re-checked on a second, independent sample with random outcomes.

Usage: inv_repair_scan.py circuit.kmb hmr_cost.json [--n 2048] [--after 3000] [--out hits.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402

MAX_X = 3_133_452
WIDTH = 22


@njit(cache=True)
def _reduce(r, basis, pw, pb, n):
    for j in range(n):
        if r[pw[j]] & pb[j]:
            r ^= basis[j]
    return r


@njit(cache=True)
def span_test(singles, targets, exclude):
    """For each target t: is it in span{1, s_i, s_i s_j : i, j not excluded}? Returns bool[T]."""
    nq, W = singles.shape
    K = 1 + nq + nq * (nq - 1) // 2
    basis = np.zeros((K, W), np.uint64)
    pw = np.zeros(K, np.int64)
    pb = np.zeros(K, np.uint64)
    n = 0
    ones = np.empty(W, np.uint64)
    for w in range(W):
        ones[w] = np.uint64(0xFFFFFFFFFFFFFFFF)
    for k in range(-1, nq):
        if k >= 0 and exclude[k]:
            continue
        for l in range(k, nq):
            if l >= 0 and exclude[l]:
                continue
            if k == -1 and l == -1:
                r = ones.copy()
            elif k == -1:
                r = singles[l].copy()
            elif k == l:
                continue
            else:
                r = singles[k] & singles[l]
            r = _reduce(r, basis, pw, pb, n)
            for w in range(W):
                if r[w] != 0:
                    basis[n] = r
                    pw[n] = w
                    pb[n] = r[w] & (~r[w] + np.uint64(1))
                    n += 1
                    break
    T = targets.shape[0]
    out = np.zeros(T, np.bool_)
    for t in range(T):
        r = _reduce(targets[t].copy(), basis, pw, pb, n)
        z = True
        for w in range(W):
            if r[w] != 0:
                z = False
                break
        out[t] = z
    return out


def sample_state(lines, xs, zero_outcomes, seed, want_steps, want_hmr):
    """Run the circuit on the sampled xs; return {step: q-matrix before step}, {hmr step: v}."""
    n = len(xs)
    st = State(lines, max_x=n, width=WIDTH, seed=seed)
    words = st.nwords
    xs = np.asarray(xs, dtype=np.uint64)
    for i in range(WIDTH):
        st.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), words)
    if zero_outcomes:
        class _Zero:
            def integers(self, lo, hi, size=None, dtype=None):
                return np.zeros(size, dtype=dtype)
        st.rng = _Zero()
    snaps, vals = {}, {}

    def on_op(step, op, qs, m, s):
        if step in want_steps:
            snaps[step] = s.q.copy()
        if step in want_hmr:
            vals[step] = s.q[qs[0]].copy()
    st.run(on_op)
    return snaps, vals


def stratified(rng, n):
    """x sample that covers every bit length (rare small-x classes included), padded uniformly."""
    per = max(8, n // (2 * WIDTH))
    parts = []
    for L in range(1, WIDTH + 1):
        lo, hi = 1 << (L - 1), min((1 << L) - 1, MAX_X)
        if hi - lo + 1 <= per:
            parts.append(np.arange(lo, hi + 1))
        else:
            parts.append(rng.choice(np.arange(lo, hi + 1), per, replace=False))
    parts.append(np.array([MAX_X]))
    xs = np.unique(np.concatenate(parts))
    extra = rng.integers(1, MAX_X + 1, max(0, n - len(xs)))
    return np.unique(np.concatenate([xs, extra]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("hmr_cost")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--after", type=int, default=3000, help="steps after the HMR to try deferral")
    ap.add_argument("--out", default="repair_hits.json")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    cost = {int(k): v for k, v in json.load(open(args.hmr_cost)).items()}
    nsteps = len(lines)

    # last touch of the erased qubit before each HMR; skip conditional HMRs
    targets = {}
    for h in sorted(cost):
        op, toks, qs, cond = parse(lines[h])
        if cond is not None:
            continue
        q = qs[0]
        lt = h
        for s in range(h - 1, -1, -1):
            o, _, qq, _ = parse(lines[s])
            if q in qq:
                lt = s
                break
        targets[h] = (q, lt)
    want = set()
    for h, (q, lt) in targets.items():
        want.update(range(lt + 1, min(nsteps, h + args.after) + 1))
    want = {s for s in want if s < nsteps}
    print(f"{len(targets)} unconditional costly HMRs, {len(want)} steps to test", flush=True)

    rng = np.random.default_rng(5)
    xs = stratified(rng, args.n)
    snaps, vals = sample_state(lines, xs, True, 1, want, set(targets))
    print("simulated", flush=True)

    hits = {h: [] for h in targets}
    for s in sorted(want):
        if s not in snaps:          # PUSH/POP lines carry no state of their own
            continue
        qm = snaps[s]
        hs = [h for h, (q, lt) in targets.items() if lt < s <= h + args.after]
        if not hs:
            continue
        # before or at the HMR: exclude the erased qubit; after: everything is fair
        groups = {}
        for h in hs:
            q, lt = targets[h]
            key = q if s <= h else -1
            groups.setdefault(key, []).append(h)
        for key, hh in groups.items():
            exc = np.zeros(qm.shape[0], np.bool_)
            if key >= 0:
                exc[key] = True
            T = np.stack([vals[h] for h in hh])
            ok = span_test(qm, T, exc)
            for h, o in zip(hh, ok):
                if o:
                    hits[h].append(s)
    del snaps

    # independent re-check on fresh x with random outcomes, at the first and last hit of each run
    xs2 = stratified(np.random.default_rng(77), args.n)
    check = set()
    for h, ss in hits.items():
        if ss:
            check.update([ss[0], ss[-1]])
    # (all hit steps are op lines, so the re-run below snapshots each of them)
    snaps2, vals2 = sample_state(lines, xs2, False, 9, check, set(targets))
    report = []
    for h in sorted(targets):
        ss = hits[h]
        q, lt = targets[h]
        rec = {"hmr": h, "qubit": q, "last_touch": lt, "fire_cost": cost[h], "line": lines[h]}
        if ss:
            runs, a = [], ss[0]
            for i in range(1, len(ss) + 1):
                if i == len(ss) or ss[i] != ss[i - 1] + 1:
                    runs.append((a, ss[i - 1]))
                    if i < len(ss):
                        a = ss[i]
            rec["runs"] = runs
            conf = []
            for s in (ss[0], ss[-1]):
                exc = np.zeros(snaps2[s].shape[0], np.bool_)
                if s <= h:
                    exc[q] = True
                conf.append(bool(span_test(snaps2[s], vals2[h][None, :], exc)[0]))
            rec["recheck"] = conf
        report.append(rec)
        tag = "HIT " if ss else "    "
        print(f"{tag} hmr {h:6d} q{q:<2d} cost {cost[h]:.0f} last_touch {lt:6d} "
              f"runs {rec.get('runs', [])[:4]} recheck {rec.get('recheck')}", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    nhit = sum(1 for r in report if r.get("runs"))
    print(f"{nhit} of {len(report)} costly HMRs have a quadratic window; "
          f"expected saving if all used: {sum(r['fire_cost'] for r in report if r.get('runs')) / 2:.1f} Toffolis/shot")


if __name__ == "__main__":
    main()
