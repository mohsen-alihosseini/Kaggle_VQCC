"""Which repair rebuilds could be replaced by a kept copy? (invsqrt, own analysis)

A costly repair (fired when its HMR outcome is 1) rebuilds intermediate values with conditioned
Toffolis (`CCX a b t if b_h`), uses them for the sign fix, and erases them again. Each rebuilt value
existed earlier in the circuit (a carry computed and erased before). If a free wire held a copy from
the moment it was destroyed (step d) until the rebuild (step r), the Toffoli becomes a CX from the
copy, saving its firing probability per shot (the copy then has to be erased: free when its value
is quadratic in the other qubits there, as in the public carry-reuse rewrite).

For every conditioned CCX inside a costly repair this scan computes the value the target would
hold (the product of the controls, XOR the target), finds the latest step d at which some qubit
held that exact function of x and lost it, and counts the steps in [d, r) at which all 36 wires
are busy and none can be parked (`inv_park_cover.py` intervals). Values are simulated on a
bit-length stratified x sample with every HMR outcome 0, so conditioned gates do not fire and
the rebuilt value is computed from the gate's controls.

    python inv_rebuild_cover.py circuit.kmb hmr_cost.json early.json park.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from inv_repair_scan import WIDTH, stratified  # noqa: E402
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402


def key(v: np.ndarray) -> bytes:
    return hashlib.blake2b(v.tobytes(), digest_size=12).digest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("hmr_cost")
    ap.add_argument("early")
    ap.add_argument("park")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--cap", type=int, default=36)
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    n = len(lines)
    cost = {int(k): v for k, v in json.load(open(args.hmr_cost)).items()}
    early = json.loads(Path(args.early).read_text())
    park = json.loads(Path(args.park).read_text())

    # bits of costly HMRs, and the condition stack per step
    costly_bits = {}
    for h in cost:
        toks = lines[h].split()
        costly_bits[int(toks[2][1:])] = h
    stack = []
    cond_at = [None] * n
    for s, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op == "PUSH_CONDITION":
            stack.append(c)
        elif op == "POP_CONDITION":
            stack.pop()
        else:
            cond_at[s] = tuple(stack) + ((c,) if c is not None else ())

    xs = stratified(np.random.default_rng(5), args.n)
    xa = np.asarray(xs, dtype=np.uint64)

    def fresh():
        st = State(lines, max_x=len(xs), width=WIDTH, seed=1)
        for i in range(WIDTH):
            st.q[i] = pack_bool(((xa >> np.uint64(i)) & np.uint64(1)).astype(bool), st.nwords)
        return st

    # zero world: liveness only
    st = fresh()

    class _Forced:
        """HMR outcomes: 1 on every shot for the HMR at step `one`, else 0."""
        def __init__(self):
            self.one = -1
            self.cur = -1

        def integers(self, lo, hi, size=None, dtype=None):
            # kmx_sim draws an HMR outcome as integers(0, 2**63) ^ (integers(0, 2) << 63): all ones needs 0 in the second
            if self.cur == self.one and hi > 2:
                return np.full(size, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=dtype)
            return np.zeros(size, dtype=dtype)
    nq = st.nq
    live_m = np.zeros((n, nq), dtype=bool)
    st.rng = _Forced()
    for s, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        m = None if op in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER") else st.mask(c)
        if m is not None:
            live_m[s] = [st.q[i].any() for i in range(nq)]
        elif s:
            live_m[s] = live_m[s - 1]
        st.apply(op, toks, qs, c, m)

    targets = []
    for h in sorted(cost):
        bh = int(lines[h].split()[2][1:])
        st = fresh()
        rng = _Forced()
        rng.one = h
        st.rng = rng
        ALL = st.ALL
        last_lost = {}
        for s, ln in enumerate(lines):
            op, toks, qs, c = parse(ln)
            rng.cur = s
            if op in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER", "BIT_INVERT"):
                st.apply(op, toks, qs, c, None if op in ("PUSH_CONDITION", "POP_CONDITION") else st.mask(c))
                continue
            m = st.mask(c)
            dest = []
            if op == "HMR":
                dest = [qs[0]]
            elif op in ("X", "CX", "CCX") and m.any():
                dest = [qs[-1]]
            elif op in ("SWAP", "CSWAP") and m.any():
                dest = list(qs[-2:])
            for q in dest:
                v = st.q[q]
                if v.any() and (v ^ ALL).any():
                    last_lost[key(v)] = (s, q)
                    last_lost[key(v ^ ALL)] = (s, q)
            st.apply(op, toks, qs, c, m)
            if s > h and op == "CCX" and bh in (cond_at[s] or ()):
                v = st.q[qs[2]]
                if v.any() and (v ^ ALL).any():
                    targets.append(dict(step=s, hmr=h, line=ln, lost=last_lost.get(key(v))))
                else:
                    targets.append(dict(step=s, hmr=h, line=ln, lost=None))
            if s > h + 4000:
                break
        print(f"  hmr {h}: {sum(1 for t in targets if t['hmr'] == h)} rebuild Toffolis", flush=True)

    dead = np.zeros((n, nq), dtype=bool)
    for q, lo, e in early["intervals"]:
        dead[lo:e, q] = True
    parked = np.zeros((n, nq), dtype=bool)
    for q, t1, t2, _ in park["intervals"]:
        parked[t1:t2, q] = True
    busy = live_m & ~dead
    cap = busy.sum(axis=1) >= args.cap
    free = cap & ~((parked & busy).any(axis=1))   # cap steps with no parkable wire

    tot = 0.0
    rows = []
    for t in targets:
        if t["lost"] is None:
            rows.append((10**9, t, None))
            continue
        d, q = t["lost"]
        r = t["step"]
        unc = int(free[d:r].sum())
        rows.append((unc, t, (d, q, int(cap[d:r].sum()))))
    rows.sort(key=lambda z: z[0])
    print(f"{len(targets)} conditioned rebuild Toffolis in costly repairs")
    for unc, t, info in rows[:40]:
        if info is None:
            print(f"  step {t['step']} (hmr {t['hmr']}): value never held before")
            continue
        d, q, capn = info
        print(f"  step {t['step']} (hmr {t['hmr']}, cost {cost[t['hmr']]:.0f}): value lost at {d} from q{q}, "
              f"gap {t['step'] - d}, cap steps {capn}, uncoverable {unc}   {t['line']}")
    ok = [t for unc, t, info in rows if info is not None and unc == 0]
    print(f"coverable rebuilds: {len(ok)} (each saves ~0.5 Toffoli/shot before the copy's own erasure)")


if __name__ == "__main__":
    main()
