"""Free wires for invsqrt by parking redundant qubits, and which recomputations they pay for.

A qubit q whose value v is constant over [t1, t2] (no writes) can be *parked*: `HMR q b'` at t1
with the fix (-1)^(b' v) as Z gates (v affine in the other qubits at t1), every read of q inside
the window rewritten without q, and v rebuilt with CX gates at t2 (v affine in the others at t2).
Reads that rewrite for free: `Z q` / `CZ q a` / `CX q t` (conditioned or not) when v is affine in
the other qubits at that step (excluding t for a CX). If the window ends with q's own full-reset
HMR, no rebuild is needed and no condition holds at t1 (the HMR just moves up, keeping its bit).
None of this costs a Toffoli; CX/SWAP moves are free, so a kept value can hop between parked wires.

For every recomputation chain of `early_meas_scan.py` (a value destroyed at step a and rebuilt
with Toffolis at step b), the chain is *payable* when at every step of [a, b) at which all 36
wires are busy some wire is parkable. Affine tests are exact GF(2) ranks on a bit-length
stratified x sample with every HMR outcome 0; payable chains must then be built and verified.

    python inv_park_cover.py circuit.kmb early.json [--n 2048] [--out park.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).parent))
from inv_repair_scan import WIDTH, stratified  # noqa: E402
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402

SKIP = ("APPEND_TO_REGISTER", "REGISTER", "PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "NEG")


@njit(cache=True)
def _rank(vecs, use):
    """GF(2) rank of the rows of vecs with use[i] True, plus the all-ones row."""
    n, W = vecs.shape
    basis = np.zeros((n + 1, W), np.uint64)
    pw = np.zeros(n + 1, np.int64)
    pb = np.zeros(n + 1, np.uint64)
    r = 0
    for i in range(-1, n):
        if i >= 0 and not use[i]:
            continue
        if i == -1:
            v = np.empty(W, np.uint64)
            for w in range(W):
                v[w] = np.uint64(0xFFFFFFFFFFFFFFFF)
        else:
            v = vecs[i].copy()
        for j in range(r):
            if v[pw[j]] & pb[j]:
                v ^= basis[j]
        for w in range(W):
            if v[w] != 0:
                basis[r] = v
                pw[r] = w
                pb[r] = v[w] & (~v[w] + np.uint64(1))
                r += 1
                break
    return r


@njit(cache=True)
def affine_redundant(vecs, live):
    """out[q]: q live and its value is affine in the other live qubits."""
    n = vecs.shape[0]
    out = np.zeros(n, np.bool_)
    full = _rank(vecs, live)
    for q in range(n):
        if not live[q]:
            continue
        use = live.copy()
        use[q] = False
        out[q] = _rank(vecs, use) == full
    return out


@njit(cache=True)
def affine_in(vecs, live, q, excl):
    use = live.copy()
    use[q] = False
    if excl >= 0:
        use[excl] = False
    a = _rank(vecs, use)
    use2 = use.copy()
    use2[q] = True
    return _rank(vecs, use2) == a


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("early")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--cap", type=int, default=36)
    ap.add_argument("--out", default="park.json")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    n = len(lines)
    early = json.loads(Path(args.early).read_text())
    xs = stratified(np.random.default_rng(5), args.n)
    st = State(lines, max_x=len(xs), width=WIDTH, seed=1)
    xa = np.asarray(xs, dtype=np.uint64)
    for i in range(WIDTH):
        st.q[i] = pack_bool(((xa >> np.uint64(i)) & np.uint64(1)).astype(bool), st.nwords)

    class _Zero:
        def integers(self, lo, hi, size=None, dtype=None):
            return np.zeros(size, dtype=dtype)
    st.rng = _Zero()
    nq = st.nq

    # per step (before the op): live set, affine-redundant set, and per-op read rewritability
    live_m = np.zeros((n, nq), dtype=bool)
    red_m = np.zeros((n, nq), dtype=bool)
    events = [[] for _ in range(nq)]   # (step, kind) kind: 'w' write, 'r+' free read, 'r-' hard read, 'h' full HMR
    for s, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        if op in SKIP:
            st.apply(op, toks, qs, cond, None if op in ("PUSH_CONDITION", "POP_CONDITION") else st.mask(cond))
            if s:
                live_m[s], red_m[s] = live_m[s - 1], red_m[s - 1]
            continue
        m = st.mask(cond)
        live = np.array([st.q[i].any() for i in range(nq)])
        live_m[s] = live
        red_m[s] = affine_redundant(st.q, live)
        if op == "HMR":
            events[qs[0]].append((s, "h"))
        elif op == "X":
            events[qs[0]].append((s, "w"))
        elif op == "CX":
            c, t = qs
            ok = live[c] and affine_in(st.q, live, c, t)
            events[c].append((s, "r+" if ok or not live[c] else "r-"))
            events[t].append((s, "w"))
        elif op == "CCX":
            events[qs[0]].append((s, "r-"))
            events[qs[1]].append((s, "r-"))
            events[qs[2]].append((s, "w"))
        elif op in ("SWAP", "CSWAP"):
            for q in qs:
                events[q].append((s, "w"))
        elif op in ("Z", "CZ"):
            for q in qs:
                ok = (not live[q]) or red_m[s][q]
                events[q].append((s, "r+" if ok else "r-"))
        elif op in ("CCZ", "Z_POW"):
            for q in qs:
                events[q].append((s, "r-"))
        st.apply(op, toks, qs, cond, m)
        if s % 5000 == 0:
            print(f"  step {s}", flush=True)

    # parkable[s, q]: q can be parked across step s
    park = np.zeros((n, nq), dtype=bool)
    ivals = []
    for q in range(nq):
        ev = events[q]
        # constant windows: between consecutive writes / HMRs
        bounds = [i for i, (s, k) in enumerate(ev) if k in ("w", "h")]
        for bi in range(len(bounds)):
            lo_i = bounds[bi]
            hi_i = bounds[bi + 1] if bi + 1 < len(bounds) else None
            s0 = ev[lo_i][0]
            s1 = ev[hi_i][0] if hi_i is not None else n
            reads = [(s, k) for s, k in ev[lo_i + 1:hi_i] if k.startswith("r")]
            ends_hmr = hi_i is not None and ev[hi_i][1] == "h"
            # candidate t1: after s0, before the first hard read in each segment; t2 limited by hard reads
            hard = [s for s, k in reads if k == "r-"]
            seg_edges = [s0] + hard + [s1]
            for a, b in zip(seg_edges, seg_edges[1:]):
                # inside (a, b): only free reads; park from t1 to t2 within (a, b)
                if b - a < 2:
                    continue
                rng_steps = np.arange(a + 1, b)
                if not live_m[a + 1:b, q].any():
                    continue
                if ends_hmr and b == s1:
                    t1, t2 = a + 1, b          # move the HMR up to t1; nothing to rebuild
                else:
                    ok1 = red_m[a + 1:b, q] & live_m[a + 1:b, q]
                    if not ok1.any():
                        continue
                    t1 = a + 1 + int(np.argmax(ok1))
                    t2 = a + 1 + (len(ok1) - 1 - int(np.argmax(ok1[::-1])))
                    if t2 <= t1:
                        continue
                park[t1:t2, q] = True
                ivals.append((q, int(t1), int(t2), bool(ends_hmr and b == s1)))
    print(f"{len(ivals)} parkable intervals, {int(park.sum())} qubit-steps", flush=True)

    dead = np.zeros(n, dtype=np.int64)
    for q, lo, e in early["intervals"]:
        dead[lo:e] |= 1 << q
    deadb = np.array([[(int(d) >> q) & 1 for q in range(nq)] for d in dead], dtype=bool)
    busy = live_m & ~deadb
    nbusy = busy.sum(axis=1)
    freeable = (park & busy).sum(axis=1)
    cap = nbusy >= args.cap
    print(f"steps at the cap {int(cap.sum())}; of them with a parkable wire {int((cap & (freeable > 0)).sum())}",
          flush=True)

    chains = early["misses"] + early["candidates"]
    res = []
    for f in chains:
        a, b = f["from_step"], f["chain"][0]
        if b <= a:
            continue
        need = cap[a:b]
        short = int((need & (freeable[a:b] == 0)).sum())
        res.append(dict(step=f["step"], qubit=f["qubit"], from_step=a, chain0=b, tof=f["tof"],
                        cap_steps=int(need.sum()), uncovered=short))
    res.sort(key=lambda r: (r["uncovered"], -r["tof"]))
    pay = [r for r in res if r["uncovered"] == 0]
    print(f"payable chains: {len(pay)}, Toffolis/shot {sum(r['tof'] for r in pay):.3f}")
    for r in res[:30]:
        print(f"  value line {r['step']} q{r['qubit']} tof {r['tof']:.3f} window {r['from_step']}-{r['chain0']} "
              f"cap steps {r['cap_steps']} uncovered {r['uncovered']}")
    Path(args.out).write_text(json.dumps(dict(intervals=ivals, chains=res), indent=0, default=int))


if __name__ == "__main__":
    main()
