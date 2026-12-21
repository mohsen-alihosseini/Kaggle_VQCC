"""Cheapest paid rebuild of a parked wire, over every rebuild point in its window.

For a window (q, a, b) the parked value v is constant, so the rebuild may sit at any step e' in
(a, b]; coverage is then (a, e') and the price is the number of degree-2 terms needed to write v
out of the other wires at e' (one CCX = one Toffoli each; linear terms are free CX).

Membership in span{1, y_i, y_i y_j} is tested first (one elimination); only then is the minimal
set of products fitted greedily.

    python inv_quad_scan.py circuit.kmx --window q,a,b [...] [--stride 20] [--tail 0.35]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import load_lines  # noqa: E402
from inv_wire_map import stratified  # noqa: E402
from inv_park_cost import ZeroHMR, add_basis, reduce_basis  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--window", action="append", required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--tail", type=float, default=0.35, help="fraction of the window end to scan")
    ap.add_argument("--max-prod", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()

    wins = [tuple(int(t) for t in w.split(",")) for w in args.window]
    probe = collections.defaultdict(list)
    for q, a, b in wins:
        lo = max(a + 1, int(b - args.tail * (b - a)))
        pts = list(range(lo, b + 1, args.stride))
        if b not in pts:
            pts.append(b)
        for t in pts:
            probe[t].append((q, a, b))
    lines = load_lines(Path(args.circuit))
    print(f"{len(wins)} windows, {len(probe)} probe steps, n={args.n}")

    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq = st.nq
    ALLM = (1 << (st.nwords * 64)) - 1
    best = {}

    def score(step):
        vals = [int.from_bytes(st.q[i].tobytes(), "little") for i in range(nq)]
        for (q, a, b) in probe[step]:
            v = vals[q]
            others = [i for i in range(nq) if i != q]
            basis = []
            add_basis(ALLM, basis)
            for i in others:
                add_basis(vals[i], basis)
            lin = list(basis)
            if reduce_basis(v, basis) == 0:
                cost = 0
            else:
                prods = {}
                for i, j in itertools.combinations(others, 2):
                    r = reduce_basis(vals[i] & vals[j], basis)
                    if r:
                        prods[(i, j)] = vals[i] & vals[j]
                        add_basis(vals[i] & vals[j], basis)
                if reduce_basis(v, basis) != 0:
                    continue                                  # not even degree-2 reachable
                # greedy minimisation over the reachable set
                basis = list(lin)
                used = 0
                while used < args.max_prod:
                    r = reduce_basis(v, basis)
                    if r == 0:
                        break
                    pick, pc = None, None
                    for k, pv in prods.items():
                        rr = reduce_basis(pv, basis)
                        if rr == 0:
                            continue
                        c = (r ^ rr).bit_count()
                        if pc is None or c < pc:
                            pick, pc = k, c
                    if pick is None:
                        break
                    add_basis(prods.pop(pick), basis)
                    used += 1
                if reduce_basis(v, basis) != 0:
                    continue
                cost = used
            cur = best.get((q, a, b))
            if cur is None or (cost, -(step)) < (cur[0], -cur[1]):
                best[(q, a, b)] = (cost, step)

    want = set(probe)
    st.run(lambda step, op, qs, m, state: score(step) if step in want else None)
    if len(lines) in want:
        score(len(lines))

    print("\ncheapest rebuild found per window:")
    for (q, a, b) in wins:
        r = best.get((q, a, b))
        if r is None:
            print(f"  q{q:<3d} [{a:6d},{b:6d}) len {b - a:6d}: no degree-2 rebuild anywhere scanned")
        else:
            cost, step = r
            print(f"  q{q:<3d} [{a:6d},{b:6d}) len {b - a:6d}: {cost} Toffoli at step {step} "
                  f"(covers {step - a - 1} of {b - a - 1} window steps)")
    if args.out:
        Path(args.out).write_text(json.dumps({f"{q},{a},{b}": v for (q, a, b), v in best.items()}))


if __name__ == "__main__":
    main()
